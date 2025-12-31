from __future__ import annotations

import queue
import threading
import tkinter as tk
from dataclasses import dataclass
from tkinter import messagebox, simpledialog
from typing import Callable, Optional

from state import AgentState, AgentStateManager


@dataclass(frozen=True)
class UIEvents:
    log_queue: "queue.Queue[str]"


class ChatUI:
    def __init__(
        self,
        state: AgentStateManager,
        on_send_user_message: Callable[[str], None],
        on_toggle: Callable[[], None],
        on_request_api_key: Callable[[], Optional[str]],
        events: UIEvents,
    ) -> None:
        self._state = state
        self._on_send_user_message = on_send_user_message
        self._on_toggle = on_toggle
        self._on_request_api_key = on_request_api_key
        self._events = events

        self._root = tk.Tk()
        self._root.title("PC Agent AI (Research / Automation / Testing)")
        self._root.geometry("820x620")

        self._build()
        self._root.protocol("WM_DELETE_WINDOW", self._on_close)

        # periodic UI update
        self._root.after(80, self._tick)

    def root(self) -> tk.Tk:
        return self._root

    def run(self) -> None:
        self._root.mainloop()

    def prompt_api_key_if_needed(self) -> None:
        api_key = self._on_request_api_key()
        if api_key is None:
            messagebox.showerror("APIキーが必要です", "OpenAI APIキーが未設定のため終了します。")
            self._root.after(100, self._root.destroy)
            return

    def _build(self) -> None:
        top = tk.Frame(self._root)
        top.pack(side=tk.TOP, fill=tk.X, padx=10, pady=8)

        self._state_var = tk.StringVar(value=f"STATE: {self._state.get_state().value}")
        self._state_label = tk.Label(top, textvariable=self._state_var, font=("Segoe UI", 11, "bold"))
        self._state_label.pack(side=tk.LEFT)

        self._hotkey_label = tk.Label(top, text="Hotkey: 9 + 0 (Toggle Start/Stop)", font=("Segoe UI", 10))
        self._hotkey_label.pack(side=tk.RIGHT)

        mid = tk.Frame(self._root)
        mid.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=(0, 8))

        self._log = tk.Text(mid, wrap=tk.WORD, height=28, font=("Consolas", 10))
        self._log.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self._log.configure(state=tk.DISABLED)

        scroll = tk.Scrollbar(mid, command=self._log.yview)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self._log.configure(yscrollcommand=scroll.set)

        bottom = tk.Frame(self._root)
        bottom.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=8)

        self._entry = tk.Entry(bottom, font=("Segoe UI", 11))
        self._entry.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self._entry.bind("<Return>", lambda _e: self._send())

        send_btn = tk.Button(bottom, text="Send", width=10, command=self._send)
        send_btn.pack(side=tk.LEFT, padx=(8, 0))

        toggle_btn = tk.Button(bottom, text="Start/Stop (Hotkey 9+0)", width=22, command=self._toggle)
        toggle_btn.pack(side=tk.LEFT, padx=(8, 0))

        self._append_log(
            "注意: 実マウス/キーボード操作を行います。研究/自動化/テスト用途のみ。\n"
            "停止したい場合: ホットキー 9+0 で即時STOP。\n"
        )

    def _toggle(self) -> None:
        self._on_toggle()

    def _send(self) -> None:
        msg = self._entry.get().strip()
        if not msg:
            return
        self._entry.delete(0, tk.END)
        self._append_log(f"[USER] {msg}\n")
        self._on_send_user_message(msg)

    def _tick(self) -> None:
        self._state_var.set(f"STATE: {self._state.get_state().value}")
        try:
            while True:
                line = self._events.log_queue.get_nowait()
                self._append_log(line)
        except queue.Empty:
            pass
        self._root.after(80, self._tick)

    def _append_log(self, text: str) -> None:
        self._log.configure(state=tk.NORMAL)
        self._log.insert(tk.END, text)
        self._log.see(tk.END)
        self._log.configure(state=tk.DISABLED)

    def _on_close(self) -> None:
        try:
            self._state.set_state(AgentState.STOPPED)
        except Exception:
            pass
        self._root.destroy()


def prompt_api_key_modal(root: tk.Tk) -> Optional[str]:
    return simpledialog.askstring(
        "OpenAI API Key",
        "OpenAI APIキーを入力してください（初回のみ・暗号化して保存）:",
        show="*",
        parent=root,
    )

