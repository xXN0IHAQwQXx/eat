from __future__ import annotations

import json
import queue
import threading
import time
import tkinter as tk
from dataclasses import dataclass
from tkinter import messagebox, simpledialog, ttk
from typing import Callable, Optional

from state import AgentMessage, AgentState, AgentStatus


@dataclass
class UICommand:
    kind: str
    payload: dict


class ChatUI:
    def __init__(
        self,
        state: AgentState,
        on_user_send: Callable[[str], None],
        on_request_api_key: Callable[[], str],
        on_save_api_key: Callable[[str], None],
    ) -> None:
        self._state = state
        self._on_user_send = on_user_send
        self._on_request_api_key = on_request_api_key
        self._on_save_api_key = on_save_api_key

        self._root = tk.Tk()
        self._root.title("PC Agent AI (Research/Test Use Only)")
        self._root.geometry("820x640")

        self._ui_queue: "queue.Queue[UICommand]" = queue.Queue()

        self._build_widgets()
        self._bind_events()

        self._last_render_len = 0
        self._poll_ms = 75

    def root(self) -> tk.Tk:
        return self._root

    def post(self, kind: str, payload: dict | None = None) -> None:
        self._ui_queue.put(UICommand(kind=kind, payload=payload or {}))

    def _build_widgets(self) -> None:
        top = ttk.Frame(self._root, padding=10)
        top.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        header = ttk.Frame(top)
        header.pack(side=tk.TOP, fill=tk.X)

        self._status_var = tk.StringVar(value="Status: IDLE")
        self._status_label = ttk.Label(header, textvariable=self._status_var)
        self._status_label.pack(side=tk.LEFT)

        self._step_var = tk.StringVar(value="Step: 0")
        self._step_label = ttk.Label(header, textvariable=self._step_var)
        self._step_label.pack(side=tk.LEFT, padx=(12, 0))

        self._error_var = tk.StringVar(value="")
        self._error_label = ttk.Label(header, textvariable=self._error_var, foreground="#B00020")
        self._error_label.pack(side=tk.RIGHT)

        sep = ttk.Separator(top)
        sep.pack(side=tk.TOP, fill=tk.X, pady=8)

        chat_frame = ttk.Frame(top)
        chat_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self._chat_text = tk.Text(chat_frame, wrap=tk.WORD, state=tk.DISABLED)
        self._chat_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        scroll = ttk.Scrollbar(chat_frame, orient=tk.VERTICAL, command=self._chat_text.yview)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self._chat_text.configure(yscrollcommand=scroll.set)

        sep2 = ttk.Separator(top)
        sep2.pack(side=tk.TOP, fill=tk.X, pady=8)

        input_frame = ttk.Frame(top)
        input_frame.pack(side=tk.BOTTOM, fill=tk.X)

        self._input_var = tk.StringVar(value="")
        self._input_entry = ttk.Entry(input_frame, textvariable=self._input_var)
        self._input_entry.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self._send_button = ttk.Button(input_frame, text="Send", command=self._on_send_clicked)
        self._send_button.pack(side=tk.LEFT, padx=(8, 0))

        self._save_key_button = ttk.Button(input_frame, text="Set API Key", command=self._on_set_key_clicked)
        self._save_key_button.pack(side=tk.LEFT, padx=(8, 0))

        hint = ttk.Label(
            top,
            text="Hotkey: 9+0 to start/stop. Move mouse to top-left corner to trigger PyAutoGUI failsafe.",
            foreground="#555",
        )
        hint.pack(side=tk.BOTTOM, fill=tk.X, pady=(8, 0))

    def _bind_events(self) -> None:
        self._root.bind("<Return>", lambda _e: self._on_send_clicked())
        self._root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _on_close(self) -> None:
        if messagebox.askokcancel("Quit", "Exit PC Agent AI?"):
            self._root.quit()

    def _on_send_clicked(self) -> None:
        text = self._input_var.get().strip()
        if not text:
            return
        self._input_var.set("")
        self._on_user_send(text)

    def _on_set_key_clicked(self) -> None:
        key = simpledialog.askstring("OpenAI API Key", "Enter OpenAI API key:", show="*")
        if key is None:
            return
        key = key.strip()
        if not key:
            messagebox.showerror("Error", "API key is empty.")
            return
        try:
            self._on_save_api_key(key)
            messagebox.showinfo("Saved", "API key encrypted and saved locally.")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save API key: {e}")

    def render_loop_start(self) -> None:
        self._root.after(self._poll_ms, self._poll)

    def _poll(self) -> None:
        try:
            while True:
                cmd = self._ui_queue.get_nowait()
                self._handle_cmd(cmd)
        except queue.Empty:
            pass

        self._render_state()
        self._root.after(self._poll_ms, self._poll)

    def _handle_cmd(self, cmd: UICommand) -> None:
        if cmd.kind == "append":
            role = cmd.payload.get("role", "debug")
            content = cmd.payload.get("content", "")
            self._append_text(role, content)
        elif cmd.kind == "error":
            self._error_var.set(cmd.payload.get("message", ""))
        elif cmd.kind == "status":
            self._status_var.set(cmd.payload.get("text", ""))
        elif cmd.kind == "step":
            self._step_var.set(cmd.payload.get("text", ""))

    def _render_state(self) -> None:
        msgs = self._state.get_messages()
        if len(msgs) != self._last_render_len:
            for m in msgs[self._last_render_len :]:
                self._append_text(m.role, m.content, ts=m.ts)
            self._last_render_len = len(msgs)

        st = self._state.get_status().value
        self._status_var.set(f"Status: {st}")
        self._step_var.set(f"Step: {self._state.get_step_index()}")
        self._error_var.set(self._state.get_last_error())

    def _append_text(self, role: str, content: str, ts: Optional[float] = None) -> None:
        ts = ts if ts is not None else time.time()
        tstr = time.strftime("%H:%M:%S", time.localtime(ts))
        prefix = f"[{tstr}] {role.upper()}: "
        self._chat_text.configure(state=tk.NORMAL)
        self._chat_text.insert(tk.END, prefix + content + "\n")
        self._chat_text.configure(state=tk.DISABLED)
        self._chat_text.see(tk.END)

