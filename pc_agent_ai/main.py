from __future__ import annotations

import json
import os
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

from openai import OpenAI

from crypto import dpapi_decrypt, dpapi_encrypt
from evaluator import Evaluator
from executor import Executor, ExecutorConfig, ExecutionError
from hotkey import GlobalHotkey
from planner import Planner, PlannerConfig, PlannerError
from reflector import Reflector
from state import AgentState, AgentStatus
from ui import ChatUI
from vision import capture_screen, capture_screen_pil


def _app_dir() -> str:
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))


def _config_path() -> str:
    return os.path.join(_app_dir(), "config.json")


def _atomic_write_text(path: str, text: str) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


class ConfigStore:
    def __init__(self) -> None:
        self._path = _config_path()
        self._cfg: Dict[str, Any] = {}
        self.load()

    def load(self) -> None:
        if not os.path.exists(self._path):
            raise RuntimeError(f"config.json not found: {self._path}")
        with open(self._path, "r", encoding="utf-8") as f:
            self._cfg = json.load(f)

    def save(self) -> None:
        text = json.dumps(self._cfg, ensure_ascii=False, indent=2)
        _atomic_write_text(self._path, text)

    def get(self) -> Dict[str, Any]:
        return self._cfg

    def get_api_key(self) -> str:
        b64 = (
            self._cfg.get("secrets", {})
            .get("openai_api_key_dpapi_b64", "")
        )
        if not b64:
            return ""
        return dpapi_decrypt(b64)

    def set_api_key(self, key: str) -> None:
        if not key.strip():
            raise ValueError("API key is empty")
        b64 = dpapi_encrypt(key.strip())
        self._cfg.setdefault("secrets", {})["openai_api_key_dpapi_b64"] = b64
        self.save()


@dataclass
class AgentRuntimeConfig:
    max_steps_per_run: int
    max_actions_per_step: int
    screenshot_max_width: int
    screenshot_jpeg_quality: int
    diff_threshold: float


class AgentRunner:
    def __init__(self, state: AgentState, cfg_store: ConfigStore, ui: ChatUI) -> None:
        self._state = state
        self._cfg_store = cfg_store
        self._ui = ui
        self._thread = threading.Thread(target=self._run_loop, daemon=True)

        cfg = cfg_store.get()
        self._rt = AgentRuntimeConfig(
            max_steps_per_run=int(cfg["agent"]["max_steps_per_run"]),
            max_actions_per_step=int(cfg["agent"]["max_actions_per_step"]),
            screenshot_max_width=int(cfg["agent"]["screenshot_max_width"]),
            screenshot_jpeg_quality=int(cfg["agent"]["screenshot_jpeg_quality"]),
            diff_threshold=float(cfg["agent"]["diff_threshold"]),
        )

        self._planner_cfg = PlannerConfig(
            model=str(cfg["openai"]["model"]),
            timeout_seconds=int(cfg["openai"]["timeout_seconds"]),
            max_output_tokens=int(cfg["openai"]["max_output_tokens"]),
            max_actions_per_step=self._rt.max_actions_per_step,
        )

        ex_cfg = ExecutorConfig(
            min_wait_ms=int(cfg["agent"]["min_wait_ms"]),
            default_wait_ms=int(cfg["agent"]["default_wait_ms"]),
            max_move_per_action_px=int(cfg["safety"]["max_move_per_action_px"]),
            max_type_chars_per_action=int(cfg["safety"]["max_type_chars_per_action"]),
            max_wait_ms_per_action=int(cfg["safety"]["max_wait_ms_per_action"]),
            failsafe_top_left_abort=bool(cfg["safety"]["failsafe_top_left_abort"]),
            require_foreground_window_title_contains=str(cfg["safety"]["require_foreground_window_title_contains"]),
        )

        self._reflector = Reflector()
        self._evaluator = Evaluator(diff_threshold=self._rt.diff_threshold)
        self._executor = Executor(state, ex_cfg)

        self._client: OpenAI | None = None
        self._planner: Planner | None = None

    def start(self) -> None:
        self._thread.start()

    def _ensure_openai(self) -> None:
        if self._client is not None and self._planner is not None:
            return
        key = self._cfg_store.get_api_key()
        if not key:
            raise RuntimeError("OpenAI API key is not set. Click 'Set API Key' in UI.")
        self._client = OpenAI(api_key=key)
        self._planner = Planner(self._client, self._planner_cfg)

    def _recent_chat_for_planner(self) -> List[Tuple[str, str]]:
        msgs = self._state.get_messages()[-30:]
        out: List[Tuple[str, str]] = []
        for m in msgs:
            if m.role in ("user", "assistant"):
                out.append((m.role, m.content))
        return out

    def _run_loop(self) -> None:
        while True:
            try:
                if self._state.get_status() != AgentStatus.RUNNING:
                    time.sleep(0.05)
                    continue

                goal = self._state.get_goal()
                if not goal:
                    self._state.add_message("debug", "Goal is empty. Stopping.")
                    self._state.set_status(AgentStatus.STOPPED)
                    continue

                self._ensure_openai()
                assert self._planner is not None

                step = self._state.inc_step()
                if step > self._rt.max_steps_per_run:
                    self._state.add_message("debug", "Reached max steps. Stopping.")
                    self._state.set_status(AgentStatus.STOPPED)
                    continue

                if self._state.should_stop() or self._state.get_status() != AgentStatus.RUNNING:
                    self._state.set_status(AgentStatus.STOPPED)
                    continue

                before_full = capture_screen_pil()
                screen_small = capture_screen(
                    max_width=self._rt.screenshot_max_width,
                    jpeg_quality=self._rt.screenshot_jpeg_quality,
                )

                if self._state.should_stop() or self._state.get_status() != AgentStatus.RUNNING:
                    self._state.set_status(AgentStatus.STOPPED)
                    continue

                action_json = self._planner.plan(
                    goal=goal,
                    screen=screen_small,
                    step_index=step,
                    memory_notes=self._reflector.get_notes(),
                    recent_chat=self._recent_chat_for_planner(),
                )

                self._state.add_message("assistant", json.dumps(action_json, ensure_ascii=False, indent=2))

                if self._state.should_stop() or self._state.get_status() != AgentStatus.RUNNING:
                    self._state.set_status(AgentStatus.STOPPED)
                    continue

                self._executor.execute(action_json)

                after_full = capture_screen_pil()
                ev = self._evaluator.evaluate(before_full, after_full)
                self._state.add_message("debug", f"Evaluate: {ev.summary} diff={ev.diff_score:.2f}")
                refl = self._reflector.reflect(action_json, ev)
                self._state.add_message("debug", f"Reflect: {refl.notes}")

            except ExecutionError:
                self._state.set_status(AgentStatus.STOPPED)
                time.sleep(0.05)
            except PlannerError as e:
                self._state.set_last_error(str(e))
                self._state.add_message("debug", f"PlannerError: {e}")
                self._state.set_status(AgentStatus.STOPPED)
                time.sleep(0.1)
            except Exception as e:
                self._state.set_last_error(str(e))
                self._state.add_message("debug", f"Error: {e}")
                self._state.set_status(AgentStatus.STOPPED)
                time.sleep(0.1)


def main() -> None:
    cfg_store = ConfigStore()
    state = AgentState()

    def on_user_send(text: str) -> None:
        state.add_message("user", text)
        state.set_goal(text)

    def on_request_api_key() -> str:
        return cfg_store.get_api_key()

    def on_save_api_key(key: str) -> None:
        cfg_store.set_api_key(key)

    ui = ChatUI(state, on_user_send, on_request_api_key, on_save_api_key)

    runner = AgentRunner(state, cfg_store, ui)
    runner.start()

    def on_hotkey_toggle() -> None:
        new_status = state.toggle_running()
        if new_status == AgentStatus.RUNNING:
            if not state.get_goal().strip():
                state.add_message("debug", "Hotkey start requested but goal is empty. Send instruction first.")
                state.set_status(AgentStatus.STOPPED)
            else:
                state.add_message("debug", "RUNNING (hotkey toggle).")
        else:
            state.add_message("debug", "STOPPED (hotkey toggle).")

    combo = str(cfg_store.get()["safety"]["hotkey"])
    hk = GlobalHotkey(combo, on_hotkey_toggle)
    hk.install()

    def prompt_key_if_missing() -> None:
        if not cfg_store.get_api_key():
            state.add_message("debug", "OpenAI API key is not set. Click 'Set API Key' to store it encrypted.")

    ui.root().after(250, prompt_key_if_missing)
    ui.render_loop_start()
    ui.root().mainloop()
    hk.uninstall()
    state.request_stop()


if __name__ == "__main__":
    main()

