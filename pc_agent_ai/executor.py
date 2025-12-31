from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import pyautogui  # type: ignore

from state import AgentStateManager


class ExecutorError(RuntimeError):
    pass


@dataclass(frozen=True)
class Action:
    type: str
    x: Optional[int] = None
    y: Optional[int] = None
    text: Optional[str] = None
    ms: Optional[int] = None
    button: Optional[str] = None
    clicks: Optional[int] = None
    interval_ms: Optional[int] = None


def _clamp(n: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, n))


class Executor:
    """
    Safety-critical executor.
    - Interprets ONLY the action JSON spec (plan/actions).
    - Performs mouse/keyboard actions only when state is RUNNING.
    - Checks interrupt before and during actions for immediate stop.
    """

    def __init__(self, state: AgentStateManager) -> None:
        self._state = state
        pyautogui.FAILSAFE = True  # move mouse to corner to abort
        pyautogui.PAUSE = 0.0

    def execute_plan_json(self, plan_json: str) -> None:
        if not self._state.is_running():
            return

        try:
            payload = json.loads(plan_json)
        except Exception as e:
            raise ExecutorError(f"Invalid JSON: {e}") from e

        if not isinstance(payload, dict):
            raise ExecutorError("JSON root must be object")

        actions_raw = payload.get("actions")
        if not isinstance(actions_raw, list):
            raise ExecutorError("JSON must have 'actions' as list")

        actions = self._parse_actions(actions_raw)
        for act in actions:
            if not self._state.is_running() or self._state.interrupt_event().is_set():
                return
            self._execute_action(act)

    def _parse_actions(self, actions_raw: List[Any]) -> List[Action]:
        out: List[Action] = []
        for i, a in enumerate(actions_raw):
            if not isinstance(a, dict):
                raise ExecutorError(f"Action[{i}] must be object")
            t = a.get("type")
            if not isinstance(t, str):
                raise ExecutorError(f"Action[{i}].type must be string")
            t = t.strip().lower()

            if t == "move":
                x = a.get("x")
                y = a.get("y")
                if not isinstance(x, int) or not isinstance(y, int):
                    raise ExecutorError(f"Action[{i}] move requires int x,y")
                out.append(Action(type="move", x=x, y=y))
            elif t == "click":
                button = a.get("button")
                clicks = a.get("clicks")
                interval_ms = a.get("interval_ms")
                x = a.get("x")
                y = a.get("y")
                if button is not None and not isinstance(button, str):
                    raise ExecutorError(f"Action[{i}] click.button must be string")
                if clicks is not None and not isinstance(clicks, int):
                    raise ExecutorError(f"Action[{i}] click.clicks must be int")
                if interval_ms is not None and not isinstance(interval_ms, int):
                    raise ExecutorError(f"Action[{i}] click.interval_ms must be int")
                if x is not None and not isinstance(x, int):
                    raise ExecutorError(f"Action[{i}] click.x must be int")
                if y is not None and not isinstance(y, int):
                    raise ExecutorError(f"Action[{i}] click.y must be int")
                out.append(
                    Action(
                        type="click",
                        button=button,
                        clicks=clicks,
                        interval_ms=interval_ms,
                        x=x,
                        y=y,
                    )
                )
            elif t == "type":
                text = a.get("text")
                if not isinstance(text, str):
                    raise ExecutorError(f"Action[{i}] type requires string text")
                out.append(Action(type="type", text=text))
            elif t == "wait":
                ms = a.get("ms")
                if not isinstance(ms, int):
                    raise ExecutorError(f"Action[{i}] wait requires int ms")
                out.append(Action(type="wait", ms=ms))
            else:
                raise ExecutorError(f"Action[{i}] unknown type: {t}")
        return out

    def _screen_size(self) -> Tuple[int, int]:
        w, h = pyautogui.size()
        return int(w), int(h)

    def _execute_action(self, act: Action) -> None:
        if not self._state.is_running() or self._state.interrupt_event().is_set():
            return

        if act.type == "move":
            self._move_to(act.x, act.y)
            return

        if act.type == "click":
            if act.x is not None and act.y is not None:
                self._move_to(act.x, act.y)
                if not self._state.is_running() or self._state.interrupt_event().is_set():
                    return
            button = (act.button or "left").lower()
            if button not in ("left", "right", "middle"):
                button = "left"
            clicks = act.clicks if isinstance(act.clicks, int) and act.clicks > 0 else 1
            interval_s = (act.interval_ms / 1000.0) if isinstance(act.interval_ms, int) and act.interval_ms >= 0 else 0.0
            for _ in range(clicks):
                if not self._state.is_running() or self._state.interrupt_event().is_set():
                    return
                pyautogui.click(button=button)
                if interval_s > 0:
                    self._sleep_interruptible(interval_s)
            return

        if act.type == "type":
            self._type_interruptible(act.text or "")
            return

        if act.type == "wait":
            ms = int(act.ms or 0)
            if ms <= 0:
                return
            self._sleep_interruptible(ms / 1000.0)
            return

        raise ExecutorError(f"Unhandled action type: {act.type}")

    def _move_to(self, x: Optional[int], y: Optional[int]) -> None:
        if x is None or y is None:
            return
        w, h = self._screen_size()
        cx = _clamp(int(x), 0, max(0, w - 1))
        cy = _clamp(int(y), 0, max(0, h - 1))
        pyautogui.moveTo(cx, cy, duration=0.0)

    def _sleep_interruptible(self, seconds: float) -> None:
        end = time.time() + max(0.0, seconds)
        while time.time() < end:
            if not self._state.is_running() or self._state.interrupt_event().is_set():
                return
            time.sleep(0.01)

    def _type_interruptible(self, text: str) -> None:
        # Type char-by-char to allow immediate interruption.
        for ch in text:
            if not self._state.is_running() or self._state.interrupt_event().is_set():
                return
            pyautogui.write(ch, interval=0.0)
