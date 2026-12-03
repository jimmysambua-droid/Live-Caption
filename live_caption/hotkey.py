from __future__ import annotations

import ctypes
import threading
import time
from typing import Callable


def to_pynput(shortcut: str) -> str:
    parts = [part.strip().lower() for part in shortcut.split("+") if part.strip()]
    if len(parts) < 2:
        raise ValueError("Choose a shortcut with a modifier, such as Ctrl+Alt+V.")
    converted = []
    for part in parts:
        normalized = {"ctrl": "ctrl", "control": "ctrl", "alt": "alt", "shift": "shift", "win": "cmd", "windows": "cmd"}.get(part, part)
        converted.append(f"<{normalized}>" if normalized in {"ctrl", "alt", "shift", "cmd"} else normalized)
    return "+".join(converted)


class GlobalHotkeys:
    def __init__(
        self,
        on_paste: Callable[[], None],
        on_toggle_listening: Callable[[], None],
        on_error: Callable[[str], None],
    ):
        self.on_paste = on_paste
        self.on_toggle_listening = on_toggle_listening
        self.on_error = on_error
        self._listener = None
        self._dispatch_lock = threading.Lock()

    def set(self, paste_shortcut: str, listen_shortcut: str) -> None:
        from pynput import keyboard

        paste_key = to_pynput(paste_shortcut)
        listen_key = to_pynput(listen_shortcut)
        if paste_key == listen_key:
            raise ValueError("Choose different shortcuts for paste and start/stop.")
        self.stop()
        try:
            listener = keyboard.GlobalHotKeys(
                {
                    paste_key: self._schedule_paste,
                    listen_key: self.on_toggle_listening,
                }
            )
            listener.start()
            self._listener = listener
        except Exception as exc:
            self.on_error(f"Could not register the shortcuts: {exc}")

    def stop(self) -> None:
        listener, self._listener = self._listener, None
        if listener is not None:
            listener.stop()

    def _schedule_paste(self) -> None:
        if not self._dispatch_lock.acquire(blocking=False):
            return
        threading.Thread(target=self._press_after_release, daemon=True).start()

    def _press_after_release(self) -> None:
        try:
            if hasattr(ctypes, "windll"):
                user32 = ctypes.windll.user32
                virtual_keys = (0x11, 0x12, 0x10, 0x5B, 0x5C)
                deadline = time.monotonic() + 1.5
                while time.monotonic() < deadline:
                    if not any(user32.GetAsyncKeyState(key) & 0x8000 for key in virtual_keys):
                        break
                    time.sleep(0.01)
            time.sleep(0.05)
            self.on_paste()
        except Exception as exc:
            self.on_error(f"Could not paste the transcript: {exc}")
        finally:
            self._dispatch_lock.release()


def copy_and_paste(text_provider: Callable[[], str]) -> None:
    """Copy the saved transcript and paste it in the focused application."""
    text = text_provider()
    if not text.strip():
        return
    from pynput.keyboard import Controller, Key
    import pyperclip

    pyperclip.copy(text)
    time.sleep(0.03)
    keyboard = Controller()
    with keyboard.pressed(Key.ctrl):
        keyboard.press("v")
        keyboard.release("v")
