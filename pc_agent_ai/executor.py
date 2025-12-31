from __future__ import annotations

import time
import ctypes
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import pyautogui
import pyperclip

from state import AgentState, AgentStatus


class ExecutionError(RuntimeError):
    pass


def _get_foreground_window_title() -> str:
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    GetForegroundWindow = user32.GetForegroundWindow
    GetForegroundWindow.restype = ctypes.c_void_p
    GetWindowTextW = user32.GetWindowTextW
    GetWindowTextW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_int]
    GetWindowTextW.restype = ctypes.c_int

    hwnd = GetForegroundWindow()
    if not hwnd:
        return ""
    buf = ctypes.create_unicode_buffer(512)
    GetWindowTextW(hwnd, buf, 512)
    return buf.value or ""


@dataclass
class ExecutorConfig:
    min_wait_ms: int
    default_wait_ms: int
    max_move_per_action_px: int
    max_type_chars_per_action: int
    max_wait_ms_per_action: int
    failsafe_top_left_abort: bool
    require_foreground_window_title_contains: str


class Executor:
    """
    Pure execution logic: interprets ONLY the action JSON schema.
    Safety: refuses to act unless state is RUNNING.
    """

    def __init__(self, state: AgentState, cfg: ExecutorConfig) -> None:
        self._state = state
        self._cfg = cfg

        pyautogui.PAUSE = 0
        pyautogui.FAILSAFE = bool(cfg.failsafe_top_left_abort)

    def _ensure_running_or_abort(self) -> None:
        if self._state.get_status() != AgentStatus.RUNNING or self._state.should_stop():
            raise ExecutionError("Stopped")

    def _ensure_foreground_window_ok(self) -> None:
        required = (self._cfg.require_foreground_window_title_contains or "").strip()
        if not required:
            return
        title = _get_foreground_window_title()
        if required.lower() not in title.lower():
            raise ExecutionError(f"Foreground window title mismatch. Required contains: '{required}', actual: '{title}'")

    def execute(self, action_json: Dict[str, Any]) -> None:
        self._ensure_running_or_abort()
        self._ensure_foreground_window_ok()

        actions = action_json.get("actions", [])
        if not isinstance(actions, list):
            raise ExecutionError("Invalid actions list")

        for a in actions:
            self._ensure_running_or_abort()
            self._ensure_foreground_window_ok()
            self._execute_one(a)
            self._ensure_running_or_abort()
            time.sleep(self._cfg.min_wait_ms / 1000.0)

    def _execute_one(self, a: Dict[str, Any]) -> None:
        t = a.get("type")
        if t == "move":
            x = int(a.get("x"))
            y = int(a.get("y"))
            curx, cury = pyautogui.position()
            dx = abs(x - curx)
            dy = abs(y - cury)
            if dx > self._cfg.max_move_per_action_px or dy > self._cfg.max_move_per_action_px:
                raise ExecutionError(f"Move too large: from ({curx},{cury}) to ({x},{y})")
            pyautogui.moveTo(x, y, duration=0)
            return

        if t == "click":
            pyautogui.click()
            return

        if t == "type":
            text = a.get("text", "")
            if not isinstance(text, str):
                raise ExecutionError("type.text must be string")
            if len(text) > self._cfg.max_type_chars_per_action:
                raise ExecutionError("Text too long for one action")

            # Use clipboard paste for better reliability (handles symbols/IME cases better).
            pyperclip.copy(text)
            pyautogui.hotkey("ctrl", "v")
            return

        if t == "wait":
            ms = int(a.get("ms"))
            if ms < 0:
                ms = 0
            if ms > self._cfg.max_wait_ms_per_action:
                ms = self._cfg.max_wait_ms_per_action
            if ms == 0:
                ms = self._cfg.default_wait_ms
            time.sleep(ms / 1000.0)
            return

        raise ExecutionError(f"Unknown action type: {t}")

