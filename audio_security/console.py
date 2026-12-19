"""Thread-safe console alerts and live RMS meter rendering."""

from __future__ import annotations

import re
import sys
import threading
from datetime import datetime
from typing import Sequence

from .recorder import SavedClip
from .zone import ClipData, ZoneEvent, ZoneMonitor, ZoneState

_ANSI_CTRL_RE = re.compile(r"(\x1b\[[0-9;?]*[a-zA-Z]|[\x00-\x1f\x7f])")


def _safe_label(text: str) -> str:
    """Strip ANSI escape sequences and control characters from user-controlled labels."""
    return _ANSI_CTRL_RE.sub("", str(text))


def _bar(db: float, min_db: float = -80.0, max_db: float = 0.0, width: int = 16) -> str:
    clamped = max(min_db, min(max_db, db))
    ratio = (clamped - min_db) / (max_db - min_db)
    filled = int(round(ratio * width))
    return "#" * filled + "-" * (width - filled)


class ConsoleReporter:
    """Prints live zone alerts, saved-clip notices, and an optional live dB meter."""

    def __init__(self, show_meter: bool = True, stream=None) -> None:
        self._stream = stream or sys.stdout
        self._is_tty = bool(getattr(self._stream, "isatty", lambda: False)())
        self._show_meter = show_meter
        self._lock = threading.Lock()
        self._meter_active = False

    def _clear_meter_line_locked(self) -> None:
        if self._meter_active and self._is_tty:
            self._stream.write("\r\033[2K")
            self._meter_active = False

    def info(self, message: str) -> None:
        with self._lock:
            self._clear_meter_line_locked()
            self._stream.write(f"{message}\n")
            self._stream.flush()

    def report_event(self, event: ZoneEvent) -> None:
        ts = event.timestamp.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        cls_suffix = ""
        if event.classification_label:
            conf_str = (
                f" {event.classification_confidence * 100:.0f}%"
                if event.classification_confidence is not None
                else ""
            )
            cls_suffix = f" | AI={_safe_label(event.classification_label)}{conf_str}"

        safe_zone = _safe_label(event.zone_name)
        if event.kind == "ALERT":
            line = (
                f"[{ts}] [ALERT] {safe_zone} (Input {event.channel_index + 1}) "
                f"TRIGGERED{cls_suffix} | RMS={event.rms_db:6.1f} dBFS | Peak={event.peak_db:6.1f} dBFS "
                f"(threshold={event.threshold_db:.1f} dBFS)"
            )
            with self._lock:
                self._clear_meter_line_locked()
                self._stream.write(f"{line}\n")
                self._stream.flush()
        elif event.kind == "IGNORED":
            line = (
                f"[{ts}] [IGNORED] {safe_zone} (Input {event.channel_index + 1}) "
                f"FILTERED{cls_suffix} | RMS={event.rms_db:6.1f} dBFS | Peak={event.peak_db:6.1f} dBFS"
            )
            with self._lock:
                self._clear_meter_line_locked()
                self._stream.write(f"{line}\n")
                self._stream.flush()

    def report_saved(self, saved: SavedClip) -> None:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        clip = saved.clip
        line = (
            f"[{ts}] [SAVED] {clip.zone_name} (Input {clip.channel_index + 1}) -> "
            f"{saved.path} ({clip.duration_seconds:.2f}s, "
            f"max RMS={clip.max_rms_db:.1f} dBFS, peak={clip.peak_db:.1f} dBFS)"
        )
        with self._lock:
            self._clear_meter_line_locked()
            self._stream.write(f"{line}\n")
            self._stream.flush()

    def report_error(self, clip: ClipData, exc: Exception) -> None:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] [ERROR] Failed to save clip for {clip.zone_name}: {exc}"
        with self._lock:
            self._clear_meter_line_locked()
            self._stream.write(f"{line}\n")
            self._stream.flush()

    def render_meter(self, zones: Sequence[ZoneMonitor]) -> None:
        if not self._show_meter:
            return
        parts: list[str] = []
        for zm in zones:
            if zm.state is ZoneState.RECORDING:
                tag = "REC "
            elif zm.state is ZoneState.ANALYZING:
                tag = "CHK "
            else:
                tag = "IDLE"
            parts.append(
                f"{zm.config.name} (In{zm.config.channel_index + 1}) [{tag}] "
                f"{zm.last_rms_db:6.1f} dBFS [{_bar(zm.last_rms_db)}]"
            )
        line = " | ".join(parts)
        with self._lock:
            if self._is_tty:
                self._stream.write(f"\r\033[2K{line}")
                self._stream.flush()
                self._meter_active = True
            else:
                ts = datetime.now().strftime("%H:%M:%S")
                self._stream.write(f"[{ts}] {line}\n")
                self._stream.flush()

    def finish(self) -> None:
        with self._lock:
            if self._meter_active and self._is_tty:
                self._stream.write("\n")
                self._stream.flush()
                self._meter_active = False
