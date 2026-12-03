import json
import os
from datetime import datetime
from pathlib import Path
from threading import Lock


def data_directory() -> Path:
    root = os.environ.get("LOCALAPPDATA")
    base = Path(root) if root else Path.home() / "AppData" / "Local"
    path = base / "LiveCaption"
    path.mkdir(parents=True, exist_ok=True)
    return path


class LocalStore:
    def __init__(self) -> None:
        self.root = data_directory()
        self.settings_path = self.root / "settings.json"
        self.transcript_path = self.root / "transcript.jsonl"
        self._lock = Lock()

    def load_settings(self) -> dict:
        try:
            with self.settings_path.open("r", encoding="utf-8") as file:
                values = json.load(file)
            if isinstance(values, dict):
                return values
        except (OSError, json.JSONDecodeError):
            pass
        return {"source": "system", "hotkey": "Ctrl+Alt+V", "listen_hotkey": "Ctrl+Alt+S"}

    def save_settings(self, values: dict) -> None:
        with self._lock:
            self.settings_path.write_text(
                json.dumps(values, ensure_ascii=False, indent=2), encoding="utf-8"
            )

    def load_transcript(self) -> list[dict]:
        entries: list[dict] = []
        try:
            with self.transcript_path.open("r", encoding="utf-8") as file:
                for line in file:
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(item, dict) and item.get("text"):
                        entries.append(item)
        except OSError:
            pass
        return entries

    def append_transcript(self, source: str, text: str) -> dict:
        item = {
            "time": datetime.now().astimezone().isoformat(timespec="seconds"),
            "source": source,
            "text": text,
        }
        with self._lock:
            with self.transcript_path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(item, ensure_ascii=False) + "\n")
        return item

    def replace_transcript(self, entries: list[dict]) -> None:
        content = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in entries)
        with self._lock:
            self.transcript_path.write_text(content, encoding="utf-8")

    def delete_transcript(self) -> None:
        with self._lock:
            self.transcript_path.unlink(missing_ok=True)
