from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class AgentRunState(str, Enum):
    IDLE = "IDLE"
    RUNNING = "RUNNING"
    STOPPED = "STOPPED"


@dataclass
class ChatMessage:
    role: str  # "user" | "assistant" | "system"
    content: str
    ts: float = field(default_factory=lambda: time.time())


@dataclass
class AgentContext:
    user_instruction: str = ""
    last_plan_json: Optional[Dict[str, Any]] = None
    last_eval: Optional[Dict[str, Any]] = None
    last_reflection: Optional[Dict[str, Any]] = None
    last_screenshot_size: Optional[Tuple[int, int]] = None
    last_error: Optional[str] = None
    step: int = 0


class StateManager:
    """
    Thread-safe state manager:
    - RUNNING以外ではExecutorは一切操作しない。
    - stop_eventにより即時中断を伝播する。
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._state: AgentRunState = AgentRunState.IDLE
        self._stop_event = threading.Event()
        self._messages: List[ChatMessage] = []
        self._ctx = AgentContext()
        self._status_text: str = "IDLE"

    def get_state(self) -> AgentRunState:
        with self._lock:
            return self._state

    def is_running(self) -> bool:
        return self.get_state() == AgentRunState.RUNNING

    def stop_event(self) -> threading.Event:
        return self._stop_event

    def set_state(self, new_state: AgentRunState) -> None:
        with self._lock:
            self._state = new_state
            if new_state == AgentRunState.RUNNING:
                self._stop_event.clear()
            else:
                self._stop_event.set()
            self._status_text = new_state.value

    def request_stop(self) -> None:
        self.set_state(AgentRunState.STOPPED)

    def request_start(self) -> None:
        self.set_state(AgentRunState.RUNNING)

    def toggle(self) -> AgentRunState:
        with self._lock:
            if self._state == AgentRunState.RUNNING:
                self._state = AgentRunState.STOPPED
                self._stop_event.set()
            else:
                self._state = AgentRunState.RUNNING
                self._stop_event.clear()
            self._status_text = self._state.value
            return self._state

    def status_text(self) -> str:
        with self._lock:
            return self._status_text

    def add_message(self, role: str, content: str) -> None:
        with self._lock:
            self._messages.append(ChatMessage(role=role, content=content))

    def get_messages(self) -> List[ChatMessage]:
        with self._lock:
            return list(self._messages)

    def clear_messages(self) -> None:
        with self._lock:
            self._messages.clear()

    def update_context(
        self,
        *,
        user_instruction: Optional[str] = None,
        last_plan_json: Optional[Dict[str, Any]] = None,
        last_eval: Optional[Dict[str, Any]] = None,
        last_reflection: Optional[Dict[str, Any]] = None,
        last_screenshot_size: Optional[Tuple[int, int]] = None,
        last_error: Optional[str] = None,
        step: Optional[int] = None,
    ) -> None:
        with self._lock:
            if user_instruction is not None:
                self._ctx.user_instruction = user_instruction
            if last_plan_json is not None:
                self._ctx.last_plan_json = last_plan_json
            if last_eval is not None:
                self._ctx.last_eval = last_eval
            if last_reflection is not None:
                self._ctx.last_reflection = last_reflection
            if last_screenshot_size is not None:
                self._ctx.last_screenshot_size = last_screenshot_size
            if last_error is not None:
                self._ctx.last_error = last_error
            if step is not None:
                self._ctx.step = step

    def get_context(self) -> AgentContext:
        with self._lock:
            return AgentContext(
                user_instruction=self._ctx.user_instruction,
                last_plan_json=self._ctx.last_plan_json,
                last_eval=self._ctx.last_eval,
                last_reflection=self._ctx.last_reflection,
                last_screenshot_size=self._ctx.last_screenshot_size,
                last_error=self._ctx.last_error,
                step=self._ctx.step,
            )

