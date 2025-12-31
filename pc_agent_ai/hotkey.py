from __future__ import annotations

import threading
from typing import Callable, Optional

import keyboard


class GlobalHotkey:
    """
    Global hotkey listener using `keyboard`.
    Designed for Windows.
    """

    def __init__(self, combo: str, on_toggle: Callable[[], None]) -> None:
        self._combo = combo
        self._on_toggle = on_toggle
        self._installed = False
        self._lock = threading.Lock()
        self._hotkey_handle: Optional[int] = None

    def install(self) -> None:
        with self._lock:
            if self._installed:
                return
            self._hotkey_handle = keyboard.add_hotkey(self._combo, self._on_toggle, suppress=False, trigger_on_release=False)
            self._installed = True

    def uninstall(self) -> None:
        with self._lock:
            if not self._installed:
                return
            if self._hotkey_handle is not None:
                keyboard.remove_hotkey(self._hotkey_handle)
            self._hotkey_handle = None
            self._installed = False

