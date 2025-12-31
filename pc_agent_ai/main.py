from __future__ import annotations

import json
import os
import sys
import threading
import time
from typing import Any, Dict, Optional

from openai import OpenAI

import crypto
import evaluator
import executor
import hotkey
import planner
import reflector
import vision
from state import AgentRunState, StateManager
from ui import ChatUI, UiConfig


def _is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False)) and hasattr(sys, "_MEIPASS")


def _resource_path(rel: str) -> str:
    if _is_frozen():
        base = getattr(sys, "_MEIPASS")  # type: ignore[attr-defined]
        return os.path.join(base, rel)
    return os.path.join(os.path.dirname(__file__), rel)


def _user_config_dir() -> str:
    if sys.platform.startswith("win"):
        appdata = os.environ.get("APPDATA") or os.path.expanduser("~")
        return os.path.join(appdata, "pc_agent_ai")
    return os.path.join(os.path.expanduser("~"), ".pc_agent_ai")


def _load_effective_config() -> Dict[str, Any]:
    defaults_path = _resource_path("config.json")
    defaults = crypto.load_config(defaults_path) if os.path.exists(defaults_path) else {}

    user_dir = _user_config_dir()
    os.makedirs(user_dir, exist_ok=True)
    user_cfg_path = os.path.join(user_dir, "config.json")
    user_cfg = crypto.load_config(user_cfg_path) if os.path.exists(user_cfg_path) else {}

    merged = {}
    merged.update(defaults)
    for k, v in user_cfg.items():
        merged[k] = v
    merged["_paths"] = {"defaults": defaults_path, "user": user_cfg_path}
    return merged


def _save_user_config(cfg: Dict[str, Any]) -> None:
    user_path = (cfg.get("_paths") or {}).get("user")
    if not isinstance(user_path, str) or not user_path:
        user_dir = _user_config_dir()
        os.makedirs(user_dir, exist_ok=True)
        user_path = os.path.join(user_dir, "config.json")
    clean = dict(cfg)
    clean.pop("_paths", None)
    crypto.save_config(user_path, clean)


def _get_openai_client_and_key(ui: ChatUI, cfg: Dict[str, Any]) -> OpenAI:
    ek = crypto.config_get_encrypted_key(cfg)
    api_key: Optional[str] = None
    if ek is not None:
        try:
            api_key = crypto.decrypt_api_key_dpapi(ek)
        except Exception as e:
            ui.enqueue({"type": "error", "content": f"APIキー復号に失敗: {e}"})
            api_key = None

    if not api_key:
        api_key = ui.ask_api_key()
        if not api_key:
            raise RuntimeError("APIキーが入力されませんでした。")
        blob = crypto.encrypt_api_key_dpapi(api_key, crypto.generate_entropy())
        crypto.config_set_encrypted_key(cfg, blob)
        _save_user_config(cfg)

    return OpenAI(api_key=api_key)


def _sleep_ms_interruptible(state: StateManager, ms: int) -> bool:
    end = time.time() + max(0, ms) / 1000.0
    while time.time() < end:
        if state.stop_event().is_set() or (not state.is_running()):
            return False
        time.sleep(0.02)
    return True


class AgentController:
    def __init__(self, state: StateManager, ui: ChatUI, cfg: Dict[str, Any]) -> None:
        self._state = state
        self._ui = ui
        self._cfg = cfg
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.RLock()
        self._client: Optional[OpenAI] = None

    def ensure_client(self) -> None:
        if self._client is None:
            self._client = _get_openai_client_and_key(self._ui, self._cfg)

    def start(self) -> None:
        with self._lock:
            if self._thread and self._thread.is_alive():
                return
            self.ensure_client()
            self._state.request_start()
            self._thread = threading.Thread(target=self._loop, name="AgentLoop", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._state.request_stop()

    def toggle(self) -> None:
        new_state = self._state.toggle()
        self._ui.enqueue({"type": "status"})
        if new_state == AgentRunState.RUNNING:
            self.start()
        else:
            self.stop()

    def on_user_message(self, text: str) -> None:
        self._state.add_message("user", text)
        self._state.update_context(user_instruction=text)

    def _loop(self) -> None:
        assert self._client is not None

        openai_cfg = self._cfg.get("openai") or {}
        agent_cfg = self._cfg.get("agent") or {}
        safety_cfg = self._cfg.get("safety") or {}

        model = str(openai_cfg.get("model") or "gpt-4o-mini")
        timeout_sec = int(openai_cfg.get("timeout_sec") or 30)
        max_out = int(openai_cfg.get("max_output_tokens") or 600)
        temperature = float(openai_cfg.get("temperature") or 0.2)

        loop_interval_ms = int(agent_cfg.get("loop_interval_ms") or 150)
        max_steps = int(agent_cfg.get("max_steps_per_run") or 200)

        execu = executor.Executor(
            self._state,
            failsafe=bool(safety_cfg.get("pyautogui_failsafe", True)),
            pause_sec=float(safety_cfg.get("pyautogui_pause_sec", 0.0)),
            max_actions_per_plan=int(safety_cfg.get("max_actions_per_plan", 40)),
            max_type_chars=int(safety_cfg.get("max_type_chars", 500)),
        )

        while self._state.is_running():
            ctx = self._state.get_context()
            if not ctx.user_instruction.strip():
                _sleep_ms_interruptible(self._state, loop_interval_ms)
                continue

            if ctx.step >= max_steps:
                self._ui.enqueue({"type": "system", "content": "最大ステップ数に到達したため停止します。"})
                self._state.request_stop()
                break

            try:
                shot1 = vision.capture_screen_base64_png(max_side=1024)
                self._state.update_context(last_screenshot_size=shot1.size)

                msgs = planner.build_planner_messages(
                    user_instruction=ctx.user_instruction,
                    chat_history=self._state.get_messages(),
                    ctx=ctx,
                )
                plan_res = planner.plan_actions(
                    client=self._client,
                    model=model,
                    messages=msgs,
                    screenshot_b64_png=shot1.png_base64,
                    timeout_sec=timeout_sec,
                    max_output_tokens=max_out,
                    temperature=temperature,
                )
                self._state.update_context(last_plan_json=plan_res.plan_json, step=ctx.step + 1, last_error=None)
                self._state.add_message("assistant", json.dumps(plan_res.plan_json, ensure_ascii=False, indent=2))
                self._ui.enqueue({"type": "assistant", "content": json.dumps(plan_res.plan_json, ensure_ascii=False, indent=2)})

                if not self._state.is_running():
                    break

                exec_res = execu.execute_plan(plan_res.plan_json)
                if exec_res.error:
                    self._state.update_context(last_error=exec_res.error)
                    self._ui.enqueue({"type": "error", "content": exec_res.error})

                if not self._state.is_running():
                    break

                shot2 = vision.capture_screen_base64_png(max_side=1024)
                eval_msgs = evaluator.build_evaluator_messages(
                    user_instruction=ctx.user_instruction,
                    chat_history=self._state.get_messages(),
                    ctx=self._state.get_context(),
                    last_plan_json=plan_res.plan_json,
                    exec_error=exec_res.error,
                )
                eval_res = evaluator.evaluate(
                    client=self._client,
                    model=model,
                    messages=eval_msgs,
                    screenshot_b64_png=shot2.png_base64,
                    timeout_sec=timeout_sec,
                    max_output_tokens=max(200, int(max_out / 2)),
                    temperature=0.0,
                )
                self._state.update_context(last_eval=eval_res.eval_json)
                self._ui.enqueue({"type": "assistant", "content": f"[EVAL]\n{json.dumps(eval_res.eval_json, ensure_ascii=False, indent=2)}"})

                ref_msgs = reflector.build_reflector_messages(
                    user_instruction=ctx.user_instruction,
                    chat_history=self._state.get_messages(),
                    ctx=self._state.get_context(),
                    last_plan_json=plan_res.plan_json,
                    last_eval_json=eval_res.eval_json,
                    exec_error=exec_res.error,
                )
                ref_res = reflector.reflect(
                    client=self._client,
                    model=model,
                    messages=ref_msgs,
                    timeout_sec=timeout_sec,
                    max_output_tokens=max(200, int(max_out / 2)),
                    temperature=0.2,
                )
                self._state.update_context(last_reflection=ref_res.reflection_json)

                should_continue = True
                if isinstance(eval_res.eval_json, dict) and "should_continue" in eval_res.eval_json:
                    should_continue = bool(eval_res.eval_json.get("should_continue"))
                if not should_continue:
                    self._ui.enqueue({"type": "system", "content": "評価により継続不要と判断したため停止します。"})
                    self._state.request_stop()
                    break

            except Exception as e:
                self._state.update_context(last_error=str(e))
                self._ui.enqueue({"type": "error", "content": str(e)})
                _sleep_ms_interruptible(self._state, 300)

            _sleep_ms_interruptible(self._state, loop_interval_ms)


def main() -> None:
    cfg = _load_effective_config()
    ui_cfg = cfg.get("ui") or {}
    state = StateManager()

    controller_holder: Dict[str, Any] = {}

    def _on_send(text: str) -> None:
        controller_holder["controller"].on_user_message(text)

    def _on_toggle() -> None:
        controller_holder["controller"].toggle()

    ui = ChatUI(
        state=state,
        ui_cfg=UiConfig(
            title=str(ui_cfg.get("title") or "PC Agent AI (Research/Test)"),
            width=int(ui_cfg.get("width") or 980),
            height=int(ui_cfg.get("height") or 720),
        ),
        on_send=_on_send,
        on_toggle=_on_toggle,
    )

    controller = AgentController(state, ui, cfg)
    controller_holder["controller"] = controller

    hk = hotkey.HotkeyManager(hotkey.HotkeySpec(combo="9+0"), on_toggle=lambda: ui.root.after(0, controller.toggle))
    try:
        hk.start()
    except Exception as e:
        ui.enqueue({"type": "error", "content": f"ホットキー起動に失敗: {e}"})

    ui.enqueue({"type": "system", "content": "準備完了。指示を入力し、9+0 またはボタンで開始/停止できます。"})
    ui.run()


if __name__ == "__main__":
    main()

