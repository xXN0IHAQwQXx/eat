from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import Optional


class AgentState(str, Enum):
    IDLE = "IDLE"
    RUNNING = "RUNNING"
    STOPPED = "STOPPED"


@dataclass
class AgentRuntimeInfo:
    last_user_message: str = ""
    last_plan_json: str = ""
    last_error: str = ""
    last_reflection: str = ""
    last_update_ts: float = 0.0


class AgentStateManager:
    """
    Safety critical state holder.
    - RUNNING: only state where Executor may act
    - IDLE/STOPPED: MUST NOT perform any mouse/keyboard actions
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._state: AgentState = AgentState.IDLE
        self._interrupt_event = threading.Event()
        self._interrupt_event.set()  # not running => interrupted
        self._runtime = AgentRuntimeInfo(last_update_ts=time.time())

    def get_state(self) -> AgentState:
        with self._lock:
            return self._state

    def is_running(self) -> bool:
        return self.get_state() == AgentState.RUNNING

    def interrupt_event(self) -> threading.Event:
        """
        Set => interrupt/stop requested OR not RUNNING.
        Cleared => allowed to proceed (RUNNING).
        """
        return self._interrupt_event

    def set_state(self, new_state: AgentState) -> None:
        with self._lock:
            self._state = new_state
            if new_state == AgentState.RUNNING:
                self._interrupt_event.clear()
            else:
                self._interrupt_event.set()
            self._runtime.last_update_ts = time.time()

    def toggle_running(self) -> AgentState:
        with self._lock:
            if self._state == AgentState.RUNNING:
                self.set_state(AgentState.STOPPED)
            else:
                self.set_state(AgentState.RUNNING)
            return self._state

    def set_last_user_message(self, msg: str) -> None:
        with self._lock:
            self._runtime.last_user_message = msg
            self._runtime.last_update_ts = time.time()

    def set_last_plan_json(self, plan_json: str) -> None:
        with self._lock:
            self._runtime.last_plan_json = plan_json
            self._runtime.last_update_ts = time.time()

    def set_last_error(self, err: str) -> None:
        with self._lock:
            self._runtime.last_error = err
            self._runtime.last_update_ts = time.time()

    def set_last_reflection(self, refl: str) -> None:
        with self._lock:
            self._runtime.last_reflection = refl
            self._runtime.last_update_ts = time.time()

    def get_runtime_info(self) -> AgentRuntimeInfo:
        with self._lock:
            return AgentRuntimeInfo(
                last_user_message=self._runtime.last_user_message,
                last_plan_json=self._runtime.last_plan_json,
                last_error=self._runtime.last_error,
                last_reflection=self._runtime.last_reflection,
                last_update_ts=self._runtime.last_update_ts,
            )


class MessageQueue:
    """
    Thread-safe user instruction queue.
    """

    def __init__(self) -> None:
        self._cv = threading.Condition()
        self._queue: list[str] = []

    def put(self, msg: str) -> None:
        with self._cv:
            self._queue.append(msg)
            self._cv.notify_all()

    def get(self, *, timeout: Optional[float] = None) -> Optional[str]:
        with self._cv:
            if not self._queue:
                self._cv.wait(timeout=timeout)
            if not self._queue:
                return None
            return self._queue.pop(0)

    def clear(self) -> None:
        with self._cv:
            self._queue.clear()
            self._cv.notify_all()
