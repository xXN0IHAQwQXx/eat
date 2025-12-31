from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Callable, Optional


class HotkeyError(Exception):
    pass


@dataclass(frozen=True)
class HotkeySpec:
    combo: str  # e.g. "9+0"


class HotkeyManager:
    """
    Global hotkey handler (Windows想定):
    - 9 + 0 で RUNNING <-> STOPPED をトグル
    - コールバックはワーカースレッドで呼ばれる可能性がある（Tk直叩き禁止）
    """

    def __init__(self, spec: HotkeySpec, on_toggle: Callable[[], None]) -> None:
        self._spec = spec
        self._on_toggle = on_toggle
        self._thread: Optional[threading.Thread] = None
        self._started = threading.Event()

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return

        def _run() -> None:
            try:
                import keyboard  # type: ignore
            except Exception as e:
                raise HotkeyError(f"keyboard import failed: {e}") from e

            keyboard.add_hotkey(self._spec.combo, self._on_toggle, suppress=False, trigger_on_release=False)
            self._started.set()
            keyboard.wait()

        self._thread = threading.Thread(target=_run, name="HotkeyThread", daemon=True)
        self._thread.start()
        self._started.wait(timeout=3.0)

