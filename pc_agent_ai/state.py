from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Optional


class AgentStatus(str, Enum):
    IDLE = "IDLE"
    RUNNING = "RUNNING"
    STOPPED = "STOPPED"


@dataclass
class AgentMessage:
    role: str  # "user" | "assistant" | "system" | "debug"
    content: str
    ts: float = field(default_factory=lambda: time.time())


class AgentState:
    """
    Thread-safe shared state.
    - status: IDLE / RUNNING / STOPPED
    - stop_event: immediate interruption signal
    - goal_text: user's instruction
    - chat_log: UI messages
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._status: AgentStatus = AgentStatus.IDLE
        self._goal_text: str = ""
        self._stop_event = threading.Event()
        self._step_index: int = 0
        self._chat_log: list[AgentMessage] = []
        self._on_change: Optional[Callable[[], None]] = None
        self._last_error: str = ""

    def set_on_change(self, cb: Callable[[], None]) -> None:
        with self._lock:
            self._on_change = cb

    def _changed(self) -> None:
        cb = None
        with self._lock:
            cb = self._on_change
        if cb:
            cb()

    def get_status(self) -> AgentStatus:
        with self._lock:
            return self._status

    def set_status(self, status: AgentStatus) -> None:
        with self._lock:
            self._status = status
            if status != AgentStatus.RUNNING:
                self._stop_event.set()
        self._changed()

    def toggle_running(self) -> AgentStatus:
        with self._lock:
            if self._status == AgentStatus.RUNNING:
                self._status = AgentStatus.STOPPED
                self._stop_event.set()
            else:
                self._status = AgentStatus.RUNNING
                self._stop_event.clear()
        self._changed()
        return self.get_status()

    def request_stop(self) -> None:
        with self._lock:
            self._stop_event.set()
            if self._status == AgentStatus.RUNNING:
                self._status = AgentStatus.STOPPED
        self._changed()

    def clear_stop(self) -> None:
        with self._lock:
            self._stop_event.clear()
        self._changed()

    def should_stop(self) -> bool:
        return self._stop_event.is_set()

    def set_goal(self, text: str) -> None:
        with self._lock:
            self._goal_text = text.strip()
            self._step_index = 0
        self._changed()

    def get_goal(self) -> str:
        with self._lock:
            return self._goal_text

    def inc_step(self) -> int:
        with self._lock:
            self._step_index += 1
            idx = self._step_index
        self._changed()
        return idx

    def get_step_index(self) -> int:
        with self._lock:
            return self._step_index

    def add_message(self, role: str, content: str) -> None:
        with self._lock:
            self._chat_log.append(AgentMessage(role=role, content=content))
        self._changed()

    def get_messages(self) -> list[AgentMessage]:
        with self._lock:
            return list(self._chat_log)

    def set_last_error(self, msg: str) -> None:
        with self._lock:
            self._last_error = msg
        self._changed()

    def get_last_error(self) -> str:
        with self._lock:
            return self._last_error

