from __future__ import annotations

import json
import os
import queue
import threading
import time
import tkinter as tk
from dataclasses import dataclass
from tkinter import messagebox, scrolledtext, simpledialog
from typing import Any, Callable, Dict, Optional

from state import AgentRunState, StateManager


@dataclass(frozen=True)
class UiConfig:
    title: str
    width: int
    height: int


class ChatUI:
    def __init__(
        self,
        state: StateManager,
        ui_cfg: UiConfig,
        on_send: Callable[[str], None],
        on_toggle: Callable[[], None],
    ) -> None:
        self._state = state
        self._on_send = on_send
        self._on_toggle = on_toggle
        self._q: "queue.Queue[Dict[str, Any]]" = queue.Queue()

        self.root = tk.Tk()
        self.root.title(ui_cfg.title)
        self.root.geometry(f"{ui_cfg.width}x{ui_cfg.height}")

        top = tk.Frame(self.root)
        top.pack(side=tk.TOP, fill=tk.X, padx=8, pady=6)

        self.status_var = tk.StringVar(value=f"STATE: {self._state.status_text()}  (Hotkey: 9+0)")
        self.status_label = tk.Label(top, textvariable=self.status_var, anchor="w")
        self.status_label.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.toggle_btn = tk.Button(top, text="Start/Stop (9+0)", command=self._toggle_clicked)
        self.toggle_btn.pack(side=tk.RIGHT)

        self.chat = scrolledtext.ScrolledText(self.root, wrap=tk.WORD, state=tk.DISABLED)
        self.chat.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=8, pady=6)

        bottom = tk.Frame(self.root)
        bottom.pack(side=tk.BOTTOM, fill=tk.X, padx=8, pady=8)

        self.entry = tk.Entry(bottom)
        self.entry.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.entry.bind("<Return>", lambda _e: self._send_clicked())

        self.send_btn = tk.Button(bottom, text="Send", command=self._send_clicked)
        self.send_btn.pack(side=tk.RIGHT, padx=(8, 0))

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(60, self._drain_queue)
        self.root.after(200, self._refresh_status)

    def _on_close(self) -> None:
        self._state.request_stop()
        self.root.after(120, self.root.destroy)

    def _toggle_clicked(self) -> None:
        self._on_toggle()

    def _send_clicked(self) -> None:
        text = self.entry.get().strip()
        if not text:
            return
        self.entry.delete(0, tk.END)
        self._append("user", text)
        self._on_send(text)

    def _append(self, role: str, content: str) -> None:
        self.chat.configure(state=tk.NORMAL)
        ts = time.strftime("%H:%M:%S")
        self.chat.insert(tk.END, f"[{ts}] {role}:\n{content}\n\n")
        self.chat.configure(state=tk.DISABLED)
        self.chat.see(tk.END)

    def enqueue(self, event: Dict[str, Any]) -> None:
        self._q.put(event)

    def _drain_queue(self) -> None:
        try:
            while True:
                ev = self._q.get_nowait()
                t = ev.get("type")
                if t == "assistant":
                    self._append("assistant", str(ev.get("content", "")))
                elif t == "system":
                    self._append("system", str(ev.get("content", "")))
                elif t == "status":
                    self._refresh_status()
                elif t == "error":
                    self._append("system", f"ERROR: {ev.get('content', '')}")
                else:
                    self._append("system", json.dumps(ev, ensure_ascii=False))
        except queue.Empty:
            pass
        self.root.after(60, self._drain_queue)

    def _refresh_status(self) -> None:
        self.status_var.set(f"STATE: {self._state.status_text()}  (Hotkey: 9+0)")
        self.root.after(200, self._refresh_status)

    def show_info(self, title: str, msg: str) -> None:
        messagebox.showinfo(title, msg)

    def ask_api_key(self) -> Optional[str]:
        return simpledialog.askstring("OpenAI API Key", "OpenAI APIキーを入力してください（平文保存はされません）:", show="*")

    def run(self) -> None:
        self.root.mainloop()

