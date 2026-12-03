from __future__ import annotations

import json
import os
import queue
import shutil
import socket
import subprocess
import threading
import time
import urllib.request
from collections import OrderedDict, deque
from pathlib import Path
from typing import Callable

import numpy as np

from live_caption.audio import SAMPLE_RATE, AudioCapture, AudioChunk


STREAMING_MODEL_ID = "nemotron-3.5"
STREAMING_MODEL_LABEL = "Nemotron 3.5 · streaming"


def locate_nemotron_model() -> Path | None:
    """Return the locally cached Nemotron 3.5 streaming GGUF, if present."""
    configured_root = os.environ.get("NEMO_SPEECH_MODEL_DIR")
    local_app_data = os.environ.get("LOCALAPPDATA")
    if configured_root:
        root = Path(configured_root)
    elif local_app_data:
        root = Path(local_app_data) / "NeMoSpeech" / "models"
    else:
        root = Path.home() / "AppData" / "Local" / "NeMoSpeech" / "models"
    if not root.is_dir():
        return None
    try:
        for candidate in root.rglob("*.gguf"):
            name = candidate.name.casefold()
            if "nemotron" in name and "3.5" in name and "streaming" in name:
                return candidate
    except OSError:
        return None
    return None


def locate_nemo_cli() -> str | None:
    command = shutil.which("nemo-speech") or shutil.which("nemo-speech.exe")
    if command:
        return command
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        installed = Path(local_app_data) / "Programs" / "NeMoSpeech" / "bin" / "nemo-speech.exe"
        if installed.is_file():
            return str(installed)
    return None


class NemotronStreamingService:
    """Feed captured system/microphone audio to a local NeMo-Speech.cpp server."""

    def __init__(
        self,
        model_path: Path,
        nemo_cli: str,
        on_caption: Callable[[str, str], None],
        on_status: Callable[[str], None],
        on_error: Callable[[str], None],
        initial_transcript: str = "",
        initial_source: str = "",
    ) -> None:
        self.model_path = model_path
        self.nemo_cli = nemo_cli
        self.on_caption = on_caption
        self.on_status = on_status
        self.on_error = on_error
        self._source = initial_source
        self._initial_transcript = initial_transcript.strip()
        self._completed: OrderedDict[str, str] = OrderedDict()
        self._partials: dict[str, str] = {}
        self._active_item = "current"
        self._lock = threading.RLock()
        self._audio_queue: queue.Queue[AudioChunk] = queue.Queue(maxsize=64)
        self._stop = threading.Event()
        self._capture_active = threading.Event()
        self._finish_requested = threading.Event()
        self._ready = threading.Event()
        self._server_output: deque[str] = deque(maxlen=40)
        self._capture = AudioCapture(
            self._queue_chunk,
            self.on_error,
            hop_seconds=0.16,
            wait_for_full_window=False,
        )
        self._process: subprocess.Popen | None = None
        self._thread = threading.Thread(target=self._run, name="NemotronStreaming", daemon=True)
        self._thread.start()

    @property
    def ready(self) -> bool:
        return self._ready.is_set()

    def start_capture(self, source: str) -> None:
        if not self.ready:
            raise RuntimeError("The local streaming speech model is still starting.")
        self._capture.start(source)
        self._source = source
        self._finish_requested.clear()
        self._capture_active.set()

    def stop_capture(self) -> None:
        if not self._capture_active.is_set():
            return
        self._capture.stop()
        self._capture_active.clear()
        self._finish_requested.set()

    def close(self) -> None:
        self.stop_capture()
        self._stop.set()
        self._thread.join(timeout=3.0)
        process = self._process
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                process.kill()

    def transcript_text(self) -> str:
        with self._lock:
            parts = [self._initial_transcript] if self._initial_transcript else []
            parts.extend(text for text in self._completed.values() if text)
            parts.extend(text for text in self._partials.values() if text)
        return " ".join(parts).strip()

    def _visible_text(self) -> str:
        with self._lock:
            finals = list(self._completed.values())[-6:]
            partials = [value for value in self._partials.values() if value]
            if self._initial_transcript and not finals:
                finals = [self._initial_transcript]
        return " ".join([*finals, *partials]).strip()

    def _queue_chunk(self, chunk: AudioChunk) -> None:
        if not chunk.incremental.size:
            return
        try:
            self._audio_queue.put_nowait(chunk)
            return
        except queue.Full:
            pass

        # Preserve captured speech if the local inference server is briefly
        # slower than the audio source. One larger PCM frame catches it up.
        pending: list[AudioChunk] = []
        try:
            while True:
                pending.append(self._audio_queue.get_nowait())
        except queue.Empty:
            pass
        samples = [item.incremental for item in pending if item.incremental.size]
        samples.append(chunk.incremental)
        merged_audio = np.concatenate(samples)
        merged = AudioChunk(chunk.source, merged_audio, merged_audio)
        self._audio_queue.put_nowait(merged)

    @staticmethod
    def _free_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.bind(("127.0.0.1", 0))
            return int(listener.getsockname()[1])

    def _start_server(self, port: int) -> subprocess.Popen:
        args = [
            self.nemo_cli,
            "serve",
            "--asr-model",
            str(self.model_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--no-ui",
            "--asr.backend.gpu",
            "-1",
            "--asr.endpointing.enable",
        ]
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        return subprocess.Popen(
            args,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=creation_flags,
        )

    def _read_server_output(self, process: subprocess.Popen) -> None:
        if process.stdout is None:
            return
        try:
            for line in process.stdout:
                self._server_output.append(line.rstrip())
        except (OSError, ValueError):
            pass

    def _server_failure_message(self) -> str:
        details = "\n".join(self._server_output).strip()
        message = (
            "The Nemotron local server stopped while loading. Check that the NeMo-Speech runtime and model are installed."
        )
        if details:
            message += f"\n\nServer output:\n{details[-1800:]}"
        return message

    def _wait_until_ready(self, port: int, process: subprocess.Popen) -> None:
        url = f"http://127.0.0.1:{port}/ready"
        deadline = time.monotonic() + 120.0
        while not self._stop.is_set() and time.monotonic() < deadline:
            if process.poll() is not None:
                # Allow the output reader to collect the final error line.
                time.sleep(0.1)
                raise RuntimeError(self._server_failure_message())
            try:
                with urllib.request.urlopen(url, timeout=0.5) as response:
                    ready = json.loads(response.read().decode("utf-8"))
                if ready.get("ready") is True:
                    return
            except Exception:
                pass
            time.sleep(0.2)
        if self._stop.is_set():
            return
        raise TimeoutError("Nemotron took too long to start. Restart the app and check the local model installation.")

    def _run(self) -> None:
        ws = None
        try:
            import websocket

            if not self.model_path.is_file():
                raise FileNotFoundError(
                    "Nemotron 3.5 streaming model was not found. Run `nemo-speech pull nemotron-3.5` once while online."
                )
            self.on_status("Loading Nemotron 3.5 streaming model…")
            port = self._free_port()
            self._process = self._start_server(port)
            threading.Thread(
                target=self._read_server_output,
                args=(self._process,),
                name="NemotronServerOutput",
                daemon=True,
            ).start()
            self._wait_until_ready(port, self._process)

            ws = websocket.create_connection(
                f"ws://127.0.0.1:{port}/v1/audio/transcriptions/realtime",
                timeout=5.0,
                enable_multithread=True,
            )
            self._configure_session(ws)
            ws.settimeout(0.02)
            self._ready.set()
            self.on_status("Ready — Nemotron 3.5 streaming (CPU).")

            while not self._stop.is_set():
                try:
                    chunk = self._audio_queue.get(timeout=0.02)
                except queue.Empty:
                    chunk = None
                if chunk is not None:
                    pcm = np.nan_to_num(chunk.incremental, copy=False)
                    pcm = (np.clip(pcm, -1.0, 1.0) * 32767.0).astype("<i2", copy=False)
                    self._send_audio(ws, pcm.tobytes())
                    with self._lock:
                        self._source = chunk.source
                elif self._finish_requested.is_set() and self._audio_queue.empty():
                    # Emit enough timestamped silence to cross the configured
                    # endpoint threshold and finalize the last phrase.
                    silence = bytes(int(SAMPLE_RATE * 0.16) * 2)
                    for _ in range(6):
                        if self._stop.is_set():
                            break
                        self._send_audio(ws, silence)
                    self._finish_requested.clear()
                self._receive_available(ws)
        except Exception as exc:
            if not self._stop.is_set():
                self.on_error(str(exc))
        finally:
            self._ready.clear()
            if ws is not None:
                try:
                    ws.close()
                except Exception:
                    pass
            process = self._process
            if process is not None and process.poll() is None:
                process.terminate()

    @staticmethod
    def _send_audio(ws, payload: bytes) -> None:
        """Give audio writes time to drain without slowing the receive poll."""
        # websocket-client applies one timeout to both reads and writes. The
        # 20 ms receive poll below is appropriate for checking for new events,
        # but it is too short for a send when the local ASR server is briefly
        # busy. After a long session its TCP receive buffer can fill and a
        # normal audio frame then incorrectly terminates the entire stream.
        ws.settimeout(10.0)
        try:
            ws.send_binary(payload)
        except Exception as exc:
            raise RuntimeError(f"Could not send audio to the local speech model: {exc}") from exc
        finally:
            ws.settimeout(0.02)

    def _configure_session(self, ws) -> None:
        """Wait for the server greeting and confirm settings before capture starts."""
        import websocket

        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            try:
                message = ws.recv()
            except websocket.WebSocketTimeoutException:
                continue
            event = self._decode_event(message)
            if not event:
                continue
            if event.get("type") == "error":
                raise RuntimeError(self._event_error(event))
            if event.get("type") == "session.created":
                break
        else:
            raise TimeoutError("Nemotron did not open a realtime transcription session.")

        ws.send(json.dumps({
            "type": "session.update",
            "session": {
                "sample_rate": SAMPLE_RATE,
                "language": "en-US",
                "automatic_punctuation": True,
                "endpointing_ms": 800,
            },
        }))
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            try:
                message = ws.recv()
            except websocket.WebSocketTimeoutException:
                continue
            event = self._decode_event(message)
            if not event:
                continue
            if event.get("type") == "error":
                raise RuntimeError(self._event_error(event))
            if event.get("type") == "session.updated":
                return
        raise TimeoutError("Nemotron did not confirm the English (US) audio settings.")

    @staticmethod
    def _decode_event(message) -> dict:
        if not message or not isinstance(message, str):
            return {}
        try:
            event = json.loads(message)
        except json.JSONDecodeError:
            return {}
        return event if isinstance(event, dict) else {}

    @staticmethod
    def _event_error(event: dict) -> str:
        error_body = event.get("error")
        nested_message = error_body.get("message") if isinstance(error_body, dict) else None
        return str(event.get("message") or nested_message or "Unknown NeMo-Speech error")

    def _receive_available(self, ws) -> None:
        import websocket

        try:
            message = ws.recv()
        except websocket.WebSocketTimeoutException:
            return
        if not message or not isinstance(message, str):
            return
        event = self._decode_event(message)
        if not event:
            return
        event_type = event.get("type", "")
        item_id = str(event.get("item_id") or self._active_item)
        if event_type == "conversation.item.input_audio_transcription.delta":
            delta = event.get("delta", "")
            if delta:
                with self._lock:
                    self._partials[item_id] = self._partials.get(item_id, "") + delta
                self.on_caption(self._source, self._visible_text())
        elif event_type == "conversation.item.input_audio_transcription.completed":
            final_text = str(event.get("transcript") or "").strip()
            with self._lock:
                if final_text:
                    self._completed[item_id] = final_text
                elif self._partials.get(item_id):
                    self._completed[item_id] = self._partials[item_id]
                self._partials.pop(item_id, None)
                self._active_item = f"item-{time.monotonic_ns()}"
            self.on_caption(self._source, self._visible_text())
        elif event_type == "error":
            self.on_error(f"Nemotron streaming error: {self._event_error(event)}")
