from __future__ import annotations

import json
import os
import queue
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from openai import OpenAI  # type: ignore

from crypto import EncryptedSecret, WindowsDPAPICrypto
from evaluator import EvalResult, Evaluator, EvaluatorConfig
from executor import Executor
from hotkey import HotkeyManager
from planner import Planner, PlannerConfig
from reflector import Reflector, ReflectorConfig
from state import AgentState, AgentStateManager, MessageQueue
from ui import ChatUI, UIEvents, prompt_api_key_modal
from vision import Vision


def _is_windows() -> bool:
    return sys.platform.startswith("win")


def _app_data_dir() -> Path:
    if _is_windows():
        base = os.environ.get("APPDATA") or str(Path.home())
        return Path(base) / "pc_agent_ai"
    return Path.home() / ".pc_agent_ai"


def _bundled_dir() -> Path:
    # PyInstaller support
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(getattr(sys, "_MEIPASS"))
    return Path(__file__).resolve().parent


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _save_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    tmp.replace(path)


@dataclass
class AppConfig:
    model: str
    temperature: float
    max_cycles_per_request: int
    max_actions_per_cycle: int
    vision_enabled: bool
    screenshot_max_dim: int
    encrypted_api_key_b64: Optional[str]


def _parse_config(obj: Dict[str, Any]) -> AppConfig:
    return AppConfig(
        model=str(obj.get("model", "gpt-4o-mini")),
        temperature=float(obj.get("temperature", 0.2)),
        max_cycles_per_request=int(obj.get("max_cycles_per_request", 25)),
        max_actions_per_cycle=int(obj.get("max_actions_per_cycle", 8)),
        vision_enabled=bool(obj.get("vision_enabled", True)),
        screenshot_max_dim=int(obj.get("screenshot_max_dim", 1280)),
        encrypted_api_key_b64=(None if obj.get("encrypted_api_key_b64") in (None, "", "null") else str(obj.get("encrypted_api_key_b64"))),
    )


class AgentController:
    def __init__(self, state: AgentStateManager, log_q: "queue.Queue[str]") -> None:
        self._state = state
        self._log_q = log_q
        self._messages = MessageQueue()

        self._config_path = _app_data_dir() / "config.json"
        self._cfg_obj = self._ensure_and_load_config()
        self._cfg = _parse_config(self._cfg_obj)

        self._crypto = WindowsDPAPICrypto() if _is_windows() else None
        self._client: Optional[OpenAI] = None

        self._vision = Vision(max_dim=self._cfg.screenshot_max_dim)
        self._executor = Executor(self._state)

        self._planner: Optional[Planner] = None
        self._evaluator: Optional[Evaluator] = None
        self._reflector: Optional[Reflector] = None

        self._agent_thread = threading.Thread(target=self._agent_loop, name="agent_loop", daemon=True)
        self._agent_thread.start()

    def _ensure_and_load_config(self) -> Dict[str, Any]:
        if self._config_path.exists():
            return _load_json(self._config_path)
        bundled_cfg = _bundled_dir() / "config.json"
        obj = _load_json(bundled_cfg)
        _save_json(self._config_path, obj)
        return obj

    def maybe_prompt_api_key(self, ui_root) -> Optional[str]:
        self._cfg_obj = _load_json(self._config_path)
        self._cfg = _parse_config(self._cfg_obj)
        if self._cfg.encrypted_api_key_b64:
            try:
                self._client = OpenAI(api_key=self._decrypt_api_key(self._cfg.encrypted_api_key_b64))
                self._init_brains()
                return "OK"
            except Exception as e:
                self._log(f"[ERROR] APIキー復号/初期化に失敗: {e}\n")

        if not _is_windows():
            self._log("[ERROR] Windows以外ではDPAPI暗号化が使えません。\n")
            return None

        api_key = prompt_api_key_modal(ui_root)
        if not api_key:
            return None

        enc = self._encrypt_api_key(api_key)
        self._cfg_obj["encrypted_api_key_b64"] = enc
        _save_json(self._config_path, self._cfg_obj)
        self._cfg = _parse_config(self._cfg_obj)
        self._client = OpenAI(api_key=api_key)
        self._init_brains()
        self._log("[INFO] APIキーを暗号化して保存しました。\n")
        return "OK"

    def _encrypt_api_key(self, api_key: str) -> str:
        if self._crypto is None:
            raise RuntimeError("Crypto not available")
        return self._crypto.encrypt_to_b64(api_key).b64

    def _decrypt_api_key(self, b64: str) -> str:
        if self._crypto is None:
            raise RuntimeError("Crypto not available")
        return self._crypto.decrypt_from_b64(EncryptedSecret(b64=b64))

    def _init_brains(self) -> None:
        if self._client is None:
            return
        self._planner = Planner(
            self._client,
            PlannerConfig(
                model=self._cfg.model,
                temperature=self._cfg.temperature,
                max_actions_per_cycle=self._cfg.max_actions_per_cycle,
            ),
        )
        self._evaluator = Evaluator(
            self._client,
            EvaluatorConfig(model=self._cfg.model, temperature=max(0.0, self._cfg.temperature)),
        )
        self._reflector = Reflector(
            self._client,
            ReflectorConfig(model=self._cfg.model, temperature=max(0.0, self._cfg.temperature)),
        )

    def enqueue_user_message(self, msg: str) -> None:
        self._state.set_last_user_message(msg)
        self._messages.put(msg)
        self._log("[INFO] 指示をキューに追加しました。RUNNING状態で実行されます。\n")

    def toggle(self) -> None:
        new_state = self._state.toggle_running()
        self._log(f"[INFO] トグル: {new_state.value}\n")

    def _log(self, s: str) -> None:
        try:
            self._log_q.put_nowait(s)
        except Exception:
            pass

    def _agent_loop(self) -> None:
        memory = ""
        while True:
            # Wait for a user message
            msg = self._messages.get(timeout=0.2)
            if msg is None:
                continue

            # Wait until RUNNING (or drop if STOPPED for long? keep queued behavior already)
            while not self._state.is_running():
                if self._state.get_state() == AgentState.STOPPED:
                    # Remain safe: do nothing until user starts.
                    time.sleep(0.1)
                else:
                    time.sleep(0.1)

            if self._planner is None or self._evaluator is None or self._reflector is None:
                self._log("[ERROR] OpenAI未初期化: APIキー設定を確認してください。\n")
                continue

            user_request = msg
            cycles = 0
            done = False

            while cycles < self._cfg.max_cycles_per_request and not done:
                cycles += 1
                if not self._state.is_running() or self._state.interrupt_event().is_set():
                    break

                before = self._vision.capture() if self._cfg.vision_enabled else None
                try:
                    plan_json = self._planner.plan(user_request=user_request, vision=before, memory=memory)
                except Exception as e:
                    self._state.set_last_error(str(e))
                    self._log(f"[ERROR] Planner失敗: {e}\n")
                    break

                self._state.set_last_plan_json(plan_json)
                self._log(f"[AI JSON]\n{plan_json}\n\n")

                # Act (Executor interprets ONLY JSON actions)
                try:
                    self._executor.execute_plan_json(plan_json)
                except Exception as e:
                    self._state.set_last_error(str(e))
                    self._log(f"[ERROR] Executor失敗: {e}\n")
                    break

                if not self._state.is_running() or self._state.interrupt_event().is_set():
                    break

                after = self._vision.capture() if self._cfg.vision_enabled else None
                try:
                    eval_res = self._evaluator.evaluate(user_request=user_request, last_plan_json=plan_json, after=after)
                except Exception as e:
                    self._state.set_last_error(str(e))
                    self._log(f"[ERROR] Evaluator失敗: {e}\n")
                    break

                done = bool(eval_res.done)
                self._log(f"[EVAL] done={eval_res.done} notes={eval_res.notes}\n")

                try:
                    memory = self._reflector.reflect(
                        user_request=user_request,
                        last_plan_json=plan_json,
                        eval_result=eval_res,
                        prev_memory=memory,
                    )
                    self._state.set_last_reflection(memory)
                except Exception as e:
                    self._state.set_last_error(str(e))
                    self._log(f"[ERROR] Reflector失敗: {e}\n")
                    break

                self._log(f"[REFLECT] {memory}\n")

                if not done:
                    # Small pause between cycles, interruptible
                    end = time.time() + 0.2
                    while time.time() < end:
                        if not self._state.is_running() or self._state.interrupt_event().is_set():
                            break
                        time.sleep(0.02)


def main() -> None:
    if not _is_windows():
        print("This application is intended for Windows 11.")

    state = AgentStateManager()
    log_q: "queue.Queue[str]" = queue.Queue()
    controller = AgentController(state, log_q)

    # Hotkey: 9+0 toggle
    hk = HotkeyManager(on_toggle=controller.toggle)
    try:
        hk.start()
    except Exception as e:
        log_q.put(f"[WARN] ホットキー登録に失敗: {e}\n")

    events = UIEvents(log_queue=log_q)
    ui = ChatUI(
        state=state,
        on_send_user_message=controller.enqueue_user_message,
        on_toggle=controller.toggle,
        on_request_api_key=lambda: controller.maybe_prompt_api_key(ui_root=ui.root()),
        events=events,
    )

    ui.prompt_api_key_if_needed()
    ui.run()


if __name__ == "__main__":
    main()

