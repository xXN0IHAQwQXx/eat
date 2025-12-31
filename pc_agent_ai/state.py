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


@dataclass(frozen=True)
class StateSnapshot:
    state: AgentState
    generation: int
    last_change_ts: float
    run_requested: bool


class StateManager:
    """
    Thread-safe state machine and stop token.

    Safety invariants:
    - Only RUNNING allows any physical input actions.
    - STOPPED/IDLE must not execute actions.
    - stop_event is set for any non-RUNNING transition.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._state: AgentState = AgentState.IDLE
        self._generation: int = 0
        self._last_change_ts: float = time.time()
        self._run_requested: bool = False
        self._stop_event = threading.Event()
        self._stop_event.set()

    def snapshot(self) -> StateSnapshot:
        with self._lock:
            return StateSnapshot(
                state=self._state,
                generation=self._generation,
                last_change_ts=self._last_change_ts,
                run_requested=self._run_requested,
            )

    def is_running(self) -> bool:
        with self._lock:
            return self._state == AgentState.RUNNING

    def stop_event(self) -> threading.Event:
        return self._stop_event

    def set_state(self, new_state: AgentState) -> None:
        with self._lock:
            if new_state == self._state:
                return
            self._state = new_state
            self._generation += 1
            self._last_change_ts = time.time()
            if new_state == AgentState.RUNNING:
                self._run_requested = True
                self._stop_event.clear()
            else:
                self._run_requested = False
                self._stop_event.set()

    def request_toggle(self) -> AgentState:
        with self._lock:
            if self._state == AgentState.RUNNING:
                self.set_state(AgentState.STOPPED)
                return AgentState.STOPPED
            self.set_state(AgentState.RUNNING)
            return AgentState.RUNNING

    def request_stop(self) -> None:
        self.set_state(AgentState.STOPPED)

    def request_idle(self) -> None:
        self.set_state(AgentState.IDLE)

    def block_if_not_running(self, timeout_s: Optional[float] = None) -> bool:
        """
        Returns True if RUNNING was observed, False if timed out.
        """
        start = time.time()
        while True:
            if self.is_running():
                return True
            if timeout_s is not None and (time.time() - start) >= timeout_s:
                return False
            time.sleep(0.05)

