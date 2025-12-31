from __future__ import annotations

import threading
from typing import Callable, Optional


class HotkeyManager:
    """
    Global hotkey:
      - "9 + 0" to toggle start/stop.
    """

    def __init__(self, on_toggle: Callable[[], None]) -> None:
        self._on_toggle = on_toggle
        self._started = False
        self._lock = threading.Lock()
        self._keyboard = None
        self._hotkey_handle: Optional[int] = None

    def start(self) -> None:
        with self._lock:
            if self._started:
                return
            import keyboard  # type: ignore

            self._keyboard = keyboard
            # Using a chord hotkey; keyboard accepts '9+0'
            self._hotkey_handle = self._keyboard.add_hotkey("9+0", self._safe_toggle)
            self._started = True

    def stop(self) -> None:
        with self._lock:
            if not self._started:
                return
            if self._keyboard is not None and self._hotkey_handle is not None:
                try:
                    self._keyboard.remove_hotkey(self._hotkey_handle)
                except Exception:
                    pass
            self._started = False
            self._hotkey_handle = None
            self._keyboard = None

    def _safe_toggle(self) -> None:
        try:
            self._on_toggle()
        except Exception:
            # Never crash the global hook thread.
            return

