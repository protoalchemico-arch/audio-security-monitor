"""Background WAV writer that persists triggered audio clips off the audio callback thread."""

from __future__ import annotations

import logging
import os
import queue
import threading
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from .dsp import float32_to_pcm16
from .zone import ClipData

_logger = logging.getLogger(__name__)
DEFAULT_MAX_SAVED_FILES = 500
DEFAULT_MAX_RECORDINGS_BYTES = 500 * 1024 * 1024  # 500 MiB


@dataclass(frozen=True)
class SavedClip:
    """Metadata for a WAV clip written to disk."""

    path: Path
    clip: ClipData


class ClipWriter:
    """Thread-safe asynchronous WAV clip writer with retention/rotation limits."""

    def __init__(
        self,
        recordings_dir: Path,
        on_saved: Optional[Callable[[SavedClip], None]] = None,
        on_error: Optional[Callable[[ClipData, Exception], None]] = None,
        max_queue_size: int = 32,
        max_files: int = DEFAULT_MAX_SAVED_FILES,
        max_total_bytes: int = DEFAULT_MAX_RECORDINGS_BYTES,
    ) -> None:
        self.recordings_dir = Path(recordings_dir)
        self._on_saved = on_saved
        self._on_error = on_error
        self._max_files = max(1, int(max_files))
        self._max_total_bytes = max(1024 * 1024, int(max_total_bytes))
        self._queue: queue.Queue[Optional[ClipData]] = queue.Queue(maxsize=max_queue_size)
        self._state_lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self.saved_clips: list[SavedClip] = []
        self.dropped_clips: int = 0

    def start(self) -> None:
        self.ensure_running()

    def ensure_running(self) -> None:
        """Idempotently start the background WAV writer thread under a lock."""
        with self._state_lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self.recordings_dir.mkdir(parents=True, exist_ok=True)
            self._thread = threading.Thread(target=self._run, name="clip-writer", daemon=True)
            self._thread.start()

    def enqueue(self, clip: ClipData) -> bool:
        """Non-blocking enqueue safe to call from the real-time audio callback."""
        try:
            self._queue.put_nowait(clip)
            return True
        except queue.Full:
            self.dropped_clips += 1
            return False

    def stop(self, timeout: float = 10.0) -> None:
        if self._thread is None:
            return
        self._queue.put(None)
        self._thread.join(timeout=timeout)
        self._thread = None

    def _run(self) -> None:
        while True:
            clip = self._queue.get()
            if clip is None:
                self._queue.task_done()
                break
            try:
                saved = self._write_wav(clip)
                self.saved_clips.append(saved)
                if self._on_saved is not None:
                    self._on_saved(saved)
            except Exception as exc:
                if self._on_error is not None:
                    self._on_error(clip, exc)
            finally:
                self._queue.task_done()

    def _build_filename(self, clip: ClipData) -> Path:
        ts = clip.triggered_at.strftime("%Y%m%d_%H%M%S_%f")[:-3]
        peak_str = f"{clip.peak_db:.1f}dB".replace("-", "m")
        base = f"{ts}_{clip.zone_slug}_peak{peak_str}.wav"
        candidate = self.recordings_dir / base
        counter = 1
        while candidate.exists():
            candidate = self.recordings_dir / f"{ts}_{clip.zone_slug}_peak{peak_str}_{counter}.wav"
            counter += 1
        return candidate

    def _write_wav(self, clip: ClipData) -> SavedClip:
        self.recordings_dir.mkdir(parents=True, exist_ok=True)
        out_path = self._build_filename(clip)
        pcm_bytes = float32_to_pcm16(clip.samples)
        with wave.open(str(out_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)  # 16-bit PCM
            wf.setframerate(clip.samplerate)
            wf.writeframes(pcm_bytes)
        try:
            os.chmod(out_path, 0o600)
        except OSError:
            pass
        self._enforce_retention()
        return SavedClip(path=out_path, clip=clip)

    def _enforce_retention(self) -> None:
        """Evict oldest WAV clips when file count or total disk usage exceeds retention limits."""
        try:
            files = sorted(
                (p for p in self.recordings_dir.iterdir() if p.is_file() and p.suffix.lower() == ".wav"),
                key=lambda p: (p.stat().st_mtime, p.name),
            )
            total_bytes = sum(p.stat().st_size for p in files)
            while files and (len(files) > self._max_files or total_bytes > self._max_total_bytes):
                oldest = files.pop(0)
                try:
                    size = oldest.stat().st_size
                    oldest.unlink(missing_ok=True)
                    total_bytes -= size
                except OSError as exc:
                    _logger.warning("Failed to evict old clip %s: %s", oldest, exc)
                    break
        except OSError:
            pass
