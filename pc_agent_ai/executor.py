from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import pyautogui

from state import StateManager


class ExecutorError(Exception):
    pass


@dataclass(frozen=True)
class ExecutionResult:
    executed_actions: int
    stopped_early: bool
    error: Optional[str]


def _safe_int(v: Any, default: int = 0) -> int:
    try:
        return int(v)
    except Exception:
        return default


def _sleep_interruptible(stop_event, ms: int) -> bool:
    """
    Returns True if completed sleep, False if interrupted.
    """
    remaining = max(0, ms) / 1000.0
    step = 0.02
    while remaining > 0:
        if stop_event.is_set():
            return False
        t = min(step, remaining)
        time.sleep(t)
        remaining -= t
    return True


class Executor:
    """
    行動JSONのみを解釈し、実マウス/キーボード操作を行う。
    RUNNING以外では一切操作しない。
    """

    def __init__(
        self,
        state: StateManager,
        *,
        failsafe: bool = True,
        pause_sec: float = 0.0,
        max_actions_per_plan: int = 40,
        max_type_chars: int = 500,
    ) -> None:
        self._state = state
        self._max_actions_per_plan = max(1, int(max_actions_per_plan))
        self._max_type_chars = max(1, int(max_type_chars))

        pyautogui.FAILSAFE = bool(failsafe)
        pyautogui.PAUSE = float(max(0.0, pause_sec))

    def execute_plan(self, plan_json: Dict[str, Any]) -> ExecutionResult:
        if not self._state.is_running():
            return ExecutionResult(executed_actions=0, stopped_early=True, error=None)

        stop_event = self._state.stop_event()
        actions = plan_json.get("actions", [])
        if not isinstance(actions, list):
            raise ExecutorError("actions must be a list")

        executed = 0
        try:
            for a in actions[: self._max_actions_per_plan]:
                if stop_event.is_set() or (not self._state.is_running()):
                    return ExecutionResult(executed_actions=executed, stopped_early=True, error=None)

                if not isinstance(a, dict):
                    raise ExecutorError("action must be object")
                t = a.get("type")

                if t == "move":
                    x = _safe_int(a.get("x"), 0)
                    y = _safe_int(a.get("y"), 0)
                    pyautogui.moveTo(x, y, duration=0)
                    executed += 1
                    continue

                if t == "click":
                    pyautogui.click()
                    executed += 1
                    continue

                if t == "type":
                    text = a.get("text", "")
                    if not isinstance(text, str):
                        raise ExecutorError("type.text must be string")
                    text = text[: self._max_type_chars]
                    for ch in text:
                        if stop_event.is_set() or (not self._state.is_running()):
                            return ExecutionResult(executed_actions=executed, stopped_early=True, error=None)
                        pyautogui.write(ch, interval=0)
                    executed += 1
                    continue

                if t == "wait":
                    ms = _safe_int(a.get("ms"), 0)
                    ok = _sleep_interruptible(stop_event, ms)
                    executed += 1
                    if not ok:
                        return ExecutionResult(executed_actions=executed, stopped_early=True, error=None)
                    continue

                raise ExecutorError(f"Unsupported action type: {t}")

        except pyautogui.FailSafeException:
            self._state.request_stop()
            return ExecutionResult(executed_actions=executed, stopped_early=True, error="pyautogui FAILSAFE triggered")
        except Exception as e:
            self._state.request_stop()
            return ExecutionResult(executed_actions=executed, stopped_early=True, error=str(e))

        return ExecutionResult(executed_actions=executed, stopped_early=False, error=None)

