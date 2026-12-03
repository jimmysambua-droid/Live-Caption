from __future__ import annotations

import os
import queue
import re
import threading
from difflib import SequenceMatcher
from pathlib import Path
from typing import Callable

import numpy as np

from live_caption.audio import HOP_SECONDS, SAMPLE_RATE, WINDOW_SECONDS, AudioCapture, AudioChunk


MAX_REFINEMENT_SECONDS = 30
SILENCE_FLOOR_RMS = 0.0005
ENERGY_FRAME_SAMPLES = int(SAMPLE_RATE * 0.2)


def _normal_word(word: str) -> str:
    return re.sub(r"[^a-z0-9']", "", word.casefold())


def _token_similarity(left: str, right: str) -> float:
    left_word = _normal_word(left)
    right_word = _normal_word(right)
    if not left_word or not right_word:
        return 0.0
    return SequenceMatcher(None, left_word, right_word).ratio()


def _sequence_similarity(left: list[str], right: list[str]) -> float:
    """Compare short overlapping hypotheses while allowing word corrections."""
    row = list(range(len(right) + 1))
    for left_index, left_word in enumerate(left, start=1):
        next_row = [left_index]
        for right_index, right_word in enumerate(right, start=1):
            replace = row[right_index - 1] + (1.0 - _token_similarity(left_word, right_word))
            remove = row[right_index] + 0.8
            insert = next_row[right_index - 1] + 0.8
            next_row.append(min(replace, remove, insert))
        row = next_row
    return max(0.0, 1.0 - row[-1] / max(len(left), len(right), 1))


def _find_revision_overlap(previous: list[str], current: list[str]) -> tuple[int, int]:
    """Find prior-tail/current-head alignment, including corrected words."""
    best_score = -1.0
    best_match = (0, 0)
    for old_count in range(1, min(8, len(previous)) + 1):
        old_tail = previous[-old_count:]
        for new_count in range(1, min(8, len(current)) + 1):
            similarity = _sequence_similarity(old_tail, current[:new_count])
            if similarity < 0.48:
                continue
            score = similarity + 0.018 * min(old_count, new_count) - 0.06 * abs(old_count - new_count)
            if score > best_score:
                best_score = score
                best_match = (old_count, new_count)
    return best_match


def _strip_previous_sentence_context(words: list[str], previous_sentence: str) -> list[str]:
    """Remove the old sentence tail that remains in a new rolling audio window."""
    old_words = previous_sentence.split()
    if len(old_words) < 2 or len(words) < 2:
        return words
    old_count, new_count = _find_revision_overlap(old_words, words)
    if old_count < 2 or new_count < 2:
        return words
    if _sequence_similarity(old_words[-old_count:], words[:new_count]) < 0.68:
        return words
    return words[new_count:]


def _has_audible_audio(samples: np.ndarray) -> bool:
    """Check short frames so sparse speech in a catch-up batch is not skipped."""
    if samples.size == 0:
        return False
    frame_count = len(samples) // ENERGY_FRAME_SAMPLES
    if frame_count:
        framed = samples[:frame_count * ENERGY_FRAME_SAMPLES].reshape(
            frame_count, ENERGY_FRAME_SAMPLES
        )
        if np.any(np.mean(framed * framed, axis=1) >= SILENCE_FLOOR_RMS ** 2):
            return True
    tail = samples[frame_count * ENERGY_FRAME_SAMPLES:]
    if tail.size:
        return float(np.sqrt(np.mean(tail * tail))) >= SILENCE_FLOOR_RMS
    return False


class RecognitionService:
    def __init__(
        self,
        model_path: Path,
        on_caption: Callable[[str, str], None],
        on_status: Callable[[str], None],
        on_error: Callable[[str], None],
        refinement_model_path: Path | None = None,
        initial_transcript: str = "",
        initial_source: str = "",
    ) -> None:
        self.model_path = model_path
        self.refinement_model_path = refinement_model_path
        self.on_caption = on_caption
        self.on_status = on_status
        self.on_error = on_error
        self._queue: queue.Queue[AudioChunk] = queue.Queue(maxsize=1)
        # Keep only a short correction backlog. Old sentence passes are less
        # useful than current captions and can otherwise consume CPU well after
        # the live decoder has moved on.
        self._refinement_queue: queue.Queue[tuple[int, str, np.ndarray] | None] = queue.Queue(maxsize=2)
        self._capture = AudioCapture(self._queue_chunk, self.on_error)
        self._stop = threading.Event()
        self._flush_requested = threading.Event()
        self._ready = threading.Event()
        self._state_lock = threading.RLock()
        self._committed_sentences = [
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?])\s+", initial_transcript)
            if sentence.strip()
        ]
        self._committed_sources = [initial_source] * len(self._committed_sentences)
        self._active_words: list[str] = []
        self._refinement_thread: threading.Thread | None = None
        if self.refinement_model_path and self.refinement_model_path.is_dir():
            self._refinement_thread = threading.Thread(target=self._run_refiner, daemon=True)
            self._refinement_thread.start()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    @property
    def ready(self) -> bool:
        return self._ready.is_set()

    def start_capture(self, source: str) -> None:
        if not self.ready:
            raise RuntimeError("The speech model is still loading.")
        self._capture.start(source)

    def stop_capture(self) -> None:
        self._capture.stop()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._flush_requested.set()

    def close(self) -> None:
        self.stop_capture()
        self._stop.set()
        if self._refinement_thread is not None:
            try:
                self._refinement_queue.put_nowait(None)
            except queue.Full:
                pass
        self._thread.join(timeout=2.0)
        if self._refinement_thread is not None:
            self._refinement_thread.join(timeout=2.0)

    def _queue_chunk(self, chunk: AudioChunk) -> None:
        try:
            self._queue.put_nowait(chunk)
        except queue.Full:
            # Keep the newest window for live decoding, but preserve skipped audio
            # in its incremental samples so the final sentence pass hears everything.
            pending: list[AudioChunk] = []
            try:
                while True:
                    pending.append(self._queue.get_nowait())
            except queue.Empty:
                pass
            same_source = all(item.source == chunk.source for item in pending)
            if pending and same_source:
                pieces = [item.incremental for item in pending if item.incremental.size]
                if chunk.incremental.size:
                    pieces.append(chunk.incremental)
                if pieces:
                    # Do not throw away the interval skipped while Whisper was
                    # busy. Decode the pending window plus all newer audio in
                    # one catch-up pass; keep the non-overlapping portion for
                    # sentence refinement separately.
                    catch_up_audio = np.concatenate(pieces)
                    decode_parts = [pending[-1].samples]
                    if chunk.incremental.size:
                        decode_parts.append(chunk.incremental)
                    decode_audio = np.concatenate(decode_parts)
                    chunk = AudioChunk(chunk.source, decode_audio, catch_up_audio)
            try:
                self._queue.put_nowait(chunk)
            except queue.Full:
                pass

    def _snapshot_text(self) -> str:
        """Return only the visible tail; the full transcript is assembled on demand."""
        with self._state_lock:
            sentences = self._committed_sentences[-6:]
            # A long unbroken speech stream must not make each UI refresh copy
            # and join the entire active utterance.
            sentences = [" ".join(sentence.split()[-80:]) for sentence in sentences]
            active = " ".join(self._active_words[-80:]).strip()
        if active:
            sentences.append(active)
        return " ".join(sentences).strip()

    def transcript_text(self) -> str:
        """Build the complete transcript only for paste/save/model switching."""
        with self._state_lock:
            sentences = list(self._committed_sentences)
            active = " ".join(self._active_words).strip()
        if active:
            sentences.append(active)
        return " ".join(sentences).strip()

    def _commit_active(self, source: str, audio: np.ndarray) -> None:
        with self._state_lock:
            sentence = " ".join(self._active_words).strip()
            self._active_words.clear()
            if not sentence:
                return
            sentence_id = len(self._committed_sentences)
            self._committed_sentences.append(sentence)
            self._committed_sources.append(source)
        self.on_caption(source, self._snapshot_text())
        # A multi-minute uninterrupted utterance is too expensive for a useful
        # sentence-level correction pass. Keep its live transcript, but leave
        # the heavy refiner for bounded phrases.
        if (
            self._refinement_thread is not None
            and audio.size
            and len(audio) <= SAMPLE_RATE * MAX_REFINEMENT_SECONDS
        ):
            job = (sentence_id, source, audio.copy())
            try:
                self._refinement_queue.put_nowait(job)
            except queue.Full:
                try:
                    self._refinement_queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self._refinement_queue.put_nowait(job)
                except queue.Full:
                    pass

    def _run_refiner(self) -> None:
        try:
            from faster_whisper import WhisperModel

            model = None
            while not self._stop.is_set():
                try:
                    job = self._refinement_queue.get(timeout=0.25)
                except queue.Empty:
                    continue
                if job is None:
                    return
                sentence_id, source, audio = job
                try:
                    if model is None:
                        assert self.refinement_model_path is not None
                        model = WhisperModel(
                            str(self.refinement_model_path),
                            device="cpu",
                            compute_type="int8",
                            # Keep the heavier final pass from taking CPU time
                            # needed by the live decoder.
                            cpu_threads=1,
                            local_files_only=True,
                        )
                    segments, _ = model.transcribe(
                        audio,
                        language="en",
                        # The live model has already supplied a hypothesis;
                        # use the larger model mainly for its better acoustic
                        # representation without a costly multi-beam search.
                        beam_size=1,
                        vad_filter=True,
                        vad_parameters={"min_silence_duration_ms": 350},
                        condition_on_previous_text=False,
                    )
                    refined = " ".join(segment.text.strip() for segment in segments).strip()
                    if refined:
                        with self._state_lock:
                            if sentence_id < len(self._committed_sentences):
                                if sentence_id > 0 and self._committed_sources[sentence_id - 1] == source:
                                    refined_words = _strip_previous_sentence_context(
                                        refined.split(), self._committed_sentences[sentence_id - 1]
                                    )
                                    refined = " ".join(refined_words)
                                self._committed_sentences[sentence_id] = refined
                        self.on_caption(source, self._snapshot_text())
                except Exception as exc:
                    self.on_error(f"Sentence refinement failed; keeping the live caption: {exc}")
        except Exception as exc:
            self.on_error(f"Accurate sentence refinement could not start: {exc}")

    def _run(self) -> None:
        try:
            if not self.model_path.is_dir():
                raise FileNotFoundError(
                    f"Offline model not found at {self.model_path}. Run download_model.py once or copy the model folder there."
                )
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            from faster_whisper import WhisperModel

            model_name = self.model_path.name.removeprefix("faster-whisper-")
            self.on_status(f"Loading {model_name} model…")
            logical_cpus = os.cpu_count() or 8
            model = WhisperModel(
                str(self.model_path),
                device="cpu",
                compute_type="int8",
                # Use enough workers to keep up with live audio while retaining
                # headroom for capture and the desktop on an 8-core CPU.
                cpu_threads=max(2, min(6, logical_cpus // 2)),
                local_files_only=True,
            )
            self._ready.set()
            refine_name = (
                self.refinement_model_path.name.removeprefix("faster-whisper-")
                if self.refinement_model_path is not None and self._refinement_thread is not None
                else None
            )
            refine_label = f" + {refine_name} sentence refinement" if refine_name else ""
            self.on_status(f"Ready — {model_name}{refine_label}.")

            active_source: str | None = None
            previous_hypothesis: list[str] = []
            utterance_audio: list[np.ndarray] = []
            quiet_windows = 0
            context_windows_remaining = (
                max(1, int(round(WINDOW_SECONDS / HOP_SECONDS)))
                if self._committed_sentences
                else 0
            )
            while not self._stop.is_set():
                if self._flush_requested.is_set():
                    had_active_words = bool(self._active_words)
                    if active_source is not None:
                        self._commit_active(active_source, self._join_audio(utterance_audio))
                    utterance_audio = []
                    previous_hypothesis = []
                    quiet_windows = 0
                    if had_active_words:
                        context_windows_remaining = max(1, int(round(WINDOW_SECONDS / HOP_SECONDS)))
                    self._flush_requested.clear()
                try:
                    chunk = self._queue.get(timeout=0.25)
                except queue.Empty:
                    continue
                if active_source is not None and chunk.source != active_source:
                    self._commit_active(active_source, self._join_audio(utterance_audio))
                    utterance_audio = []
                    previous_hypothesis = []
                    quiet_windows = 0
                    context_windows_remaining = 0
                active_source = chunk.source

                # Skip digital silence before invoking Whisper. A very low floor
                # preserves quiet speech while avoiding needless silence decodes.
                if not _has_audible_audio(chunk.samples):
                    if self._active_words:
                        if chunk.incremental.size:
                            utterance_audio.append(chunk.incremental)
                        quiet_windows += 1
                        if quiet_windows >= 2:
                            self._commit_active(chunk.source, self._join_audio(utterance_audio))
                            utterance_audio = []
                            previous_hypothesis = []
                            quiet_windows = 0
                            context_windows_remaining = max(1, int(round(WINDOW_SECONDS / HOP_SECONDS)))
                    if context_windows_remaining > 0:
                        context_windows_remaining -= 1
                    continue

                segments, _ = model.transcribe(
                    chunk.samples,
                    language="en",
                    beam_size=1,
                    # Chunks are only one second long. Whisper's chunk-level VAD
                    # can suppress quiet initial/final words; silence is already
                    # handled by the lightweight RMS endpointer below.
                    vad_filter=False,
                    condition_on_previous_text=False,
                )
                segment_list = list(segments)
                text = " ".join(segment.text.strip() for segment in segment_list).strip()
                duration = len(chunk.samples) / SAMPLE_RATE
                last_end = max((segment.end for segment in segment_list), default=0.0)
                tail_silence = max(0.0, duration - last_end)

                if text:
                    current_hypothesis = text.split()
                    with self._state_lock:
                        if (
                            context_windows_remaining > 0
                            and self._committed_sentences
                            and self._committed_sources[-1] == chunk.source
                        ):
                            current_hypothesis = _strip_previous_sentence_context(
                                current_hypothesis, self._committed_sentences[-1]
                            )
                        if not current_hypothesis:
                            text = ""
                        elif not self._active_words:
                            self._active_words.extend(current_hypothesis)
                            utterance_audio = [
                                chunk.incremental.copy()
                                if len(chunk.incremental) > len(chunk.samples)
                                else chunk.samples.copy()
                            ]
                        else:
                            old_count, new_count = _find_revision_overlap(previous_hypothesis, current_hypothesis)
                            if old_count:
                                self._active_words[:] = self._active_words[:-old_count] + current_hypothesis
                            else:
                                self._active_words.extend(current_hypothesis)
                            if chunk.incremental.size:
                                utterance_audio.append(chunk.incremental)
                    if text:
                        previous_hypothesis = current_hypothesis
                        self.on_caption(chunk.source, self._snapshot_text())
                        if tail_silence >= 0.45:
                            quiet_windows += 1
                        else:
                            quiet_windows = 0
                if not text and self._active_words:
                    if chunk.incremental.size:
                        utterance_audio.append(chunk.incremental)
                    quiet_windows += 1

                if context_windows_remaining > 0:
                    context_windows_remaining -= 1

                if self._active_words and quiet_windows >= 2:
                    self._commit_active(chunk.source, self._join_audio(utterance_audio))
                    utterance_audio = []
                    previous_hypothesis = []
                    quiet_windows = 0
                    context_windows_remaining = max(1, int(round(WINDOW_SECONDS / HOP_SECONDS)))
        except Exception as exc:
            self.on_error(str(exc))

    @staticmethod
    def _join_audio(parts: list[np.ndarray]) -> np.ndarray:
        if not parts:
            return np.empty(0, dtype=np.float32)
        if len(parts) == 1:
            return parts[0]
        return np.concatenate(parts)
