from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Callable

import numpy as np


SAMPLE_RATE = 16_000
WINDOW_SECONDS = 1.0
HOP_SECONDS = 0.5
READ_SECONDS = 0.1


@dataclass
class AudioChunk:
    source: str
    samples: np.ndarray
    incremental: np.ndarray


class AudioCapture:
    """Capture microphone and/or default output loopback on Windows."""

    def __init__(
        self,
        on_chunk: Callable[[AudioChunk], None],
        on_error: Callable[[str], None],
        *,
        hop_seconds: float = HOP_SECONDS,
        wait_for_full_window: bool = True,
    ):
        self.on_chunk = on_chunk
        self.on_error = on_error
        self.hop_seconds = hop_seconds
        self.wait_for_full_window = wait_for_full_window
        self._lock = threading.Lock()
        self._combine_lock = threading.Lock()
        self._combine_sources = False
        self._pending_chunks: dict[int, dict[str, AudioChunk]] = {}
        self._stop_event: threading.Event | None = None
        self._threads: list[threading.Thread] = []

    def start(self, source: str) -> None:
        selections = []
        if source == "system":
            selections.append("System")
        elif source == "microphone":
            selections.append("Microphone")
        elif source in {"both", "system+microphone"}:
            selections.extend(("System", "Microphone"))
        with self._lock:
            self._threads = [thread for thread in self._threads if thread.is_alive()]
            if self._threads:
                raise RuntimeError("The previous audio capture is still closing. Try starting again in a moment.")
            self._combine_sources = len(selections) == 2
            with self._combine_lock:
                self._pending_chunks.clear()
            stop_event = threading.Event()
            self._stop_event = stop_event
            self._threads = [
                threading.Thread(target=self._capture_source, args=(name, stop_event), daemon=True)
                for name in selections
            ]
            for thread in self._threads:
                thread.start()

    def stop(self) -> None:
        with self._lock:
            stop_event = self._stop_event
            threads = list(self._threads)
        if stop_event is not None:
            stop_event.set()
        for thread in threads:
            thread.join(timeout=2.0)
        with self._lock:
            self._threads = [thread for thread in threads if thread.is_alive()]
            if not self._threads:
                self._stop_event = None

    def _capture_source(self, source: str, stop_event: threading.Event) -> None:
        try:
            import soundcard as sc

            if source == "System":
                speaker = sc.default_speaker()
                device = sc.get_microphone(speaker.id, include_loopback=True)
            else:
                device = sc.default_microphone()

            window = int(SAMPLE_RATE * WINDOW_SECONDS)
            hop = max(1, int(SAMPLE_RATE * self.hop_seconds))
            read = int(SAMPLE_RATE * READ_SECONDS)
            # Keep a fixed-size rolling buffer instead of concatenating and
            # copying the whole second of audio after every 100 ms read.
            samples = np.zeros(window, dtype=np.float32)
            write_at = 0
            buffered = 0
            hop_parts: list[np.ndarray] = []
            frames_since_chunk = 0
            first_chunk = True
            chunk_index = 0
            with device.recorder(samplerate=SAMPLE_RATE, channels=1) as recorder:
                while not stop_event.is_set():
                    block = recorder.record(numframes=read)
                    if block.size == 0:
                        continue
                    mono = np.asarray(block, dtype=np.float32).reshape(-1)
                    if len(mono) >= window:
                        samples[:] = mono[-window:]
                        write_at = 0
                        buffered = window
                    else:
                        end_at = write_at + len(mono)
                        if end_at <= window:
                            samples[write_at:end_at] = mono
                        else:
                            first_length = window - write_at
                            samples[write_at:] = mono[:first_length]
                            samples[:end_at - window] = mono[first_length:]
                        write_at = end_at % window
                        buffered = min(window, buffered + len(mono))
                    hop_parts.append(mono)
                    frames_since_chunk += len(mono)
                    ready_for_audio = buffered == window or not self.wait_for_full_window
                    if ready_for_audio and frames_since_chunk >= hop:
                        if buffered < window:
                            snapshot = samples[:buffered].copy()
                        else:
                            snapshot = (
                                samples.copy()
                                if write_at == 0
                                else np.concatenate((samples[write_at:], samples[:write_at]))
                            )
                        incremental = (
                            snapshot.copy()
                            if first_chunk and self.wait_for_full_window
                            else np.concatenate(hop_parts)
                        )
                        chunk = AudioChunk(source, snapshot, incremental)
                        if self._combine_sources:
                            self._combine_chunk(source, chunk_index, chunk)
                        else:
                            self.on_chunk(chunk)
                        chunk_index += 1
                        first_chunk = False
                        hop_parts.clear()
                        frames_since_chunk = 0
        except Exception as exc:
            if not stop_event.is_set():
                if self._combine_sources:
                    stop_event.set()
                self.on_error(f"{source} audio could not start: {exc}")

    def _combine_chunk(self, source: str, index: int, chunk: AudioChunk) -> None:
        with self._combine_lock:
            waiting = self._pending_chunks.setdefault(index, {})
            waiting[source] = chunk
            if "System" not in waiting or "Microphone" not in waiting:
                for stale_index in sorted(self._pending_chunks)[:-4]:
                    self._pending_chunks.pop(stale_index, None)
                return
            system = waiting["System"]
            microphone = waiting["Microphone"]
            self._pending_chunks.pop(index, None)

        sample_count = min(len(system.samples), len(microphone.samples))
        incremental_count = min(len(system.incremental), len(microphone.incremental))
        if sample_count == 0 or incremental_count == 0:
            return
        samples = np.clip(
            (system.samples[-sample_count:] + microphone.samples[-sample_count:]) * 0.5,
            -1.0,
            1.0,
        ).astype(np.float32, copy=False)
        incremental = np.clip(
            (system.incremental[:incremental_count] + microphone.incremental[:incremental_count]) * 0.5,
            -1.0,
            1.0,
        ).astype(np.float32, copy=False)
        self.on_chunk(AudioChunk("System audio + microphone", samples, incremental))
