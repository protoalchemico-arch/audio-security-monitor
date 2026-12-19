"""Independent per-zone RMS threshold detector, DSP pre-filtering, and pre/post-trigger clip buffer."""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any, Optional

import numpy as np

from .config import VALID_SENSOR_MODES, ZoneConfig
from .dsp import HighPassFilter, calculate_peak_dbfs, calculate_rms_dbfs

CONTACT_MIN_HIGHPASS_HZ = 250.0
CONTACT_TAMPER_WINDOW_SECONDS = 2.0
CONTACT_HIT_REFRACTORY_SECONDS = 0.12


class ZoneState(str, Enum):
    IDLE = "IDLE"
    ANALYZING = "ANALYZING"
    RECORDING = "RECORDING"


@dataclass(frozen=True)
class ZoneEvent:
    """Real-time event emitted by a ZoneMonitor."""

    kind: str  # "ALERT", "IGNORED", or "CLIP_END"
    zone_name: str
    zone_slug: str
    channel_index: int
    timestamp: datetime
    rms_db: float
    peak_db: float
    threshold_db: float
    reason: str = ""
    classification_label: str = ""
    classification_category: str = ""
    classification_confidence: Optional[float] = None
    top_classes: tuple[tuple[str, float], ...] = ()
    event_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "zone_name": self.zone_name,
            "zone_slug": self.zone_slug,
            "channel_index": self.channel_index,
            "input_number": self.channel_index + 1,
            "timestamp": self.timestamp.isoformat(timespec="milliseconds"),
            "rms_db": round(self.rms_db, 2),
            "peak_db": round(self.peak_db, 2),
            "threshold_db": round(self.threshold_db, 2),
            "reason": self.reason,
            "classification_label": self.classification_label,
            "classification_category": self.classification_category,
            "classification_confidence": (
                round(self.classification_confidence, 3)
                if self.classification_confidence is not None
                else None
            ),
            "top_classes": [
                {"label": lbl, "score": round(score, 3)} for lbl, score in self.top_classes
            ],
            "event_id": self.event_id,
        }


@dataclass(frozen=True)
class AnalysisRequest:
    """Audio window emitted by a ZoneMonitor for off-thread AI sound classification."""

    token: int
    zone_slug: str
    zone_name: str
    channel_index: int
    samplerate: int
    timestamp: datetime
    rms_db: float
    peak_db: float
    threshold_db: float
    samples: np.ndarray  # 1D float32 mono raw audio (~1.0s centered on onset)


@dataclass
class ClipData:
    """Completed mono audio clip queued for disk persistence."""

    zone_name: str
    zone_slug: str
    channel_index: int
    samplerate: int
    triggered_at: datetime
    trigger_rms_db: float
    max_rms_db: float
    peak_db: float
    samples: np.ndarray  # 1D float32 array

    @property
    def duration_seconds(self) -> float:
        return float(self.samples.size) / float(self.samplerate)


class ZoneMonitor:
    """Stateful single-channel security monitor with DSP filtering, adaptive floor,
    pre/post-trigger buffering, and optional two-stage AI verification.

    Thread-safe for live threshold adjustments, arm/disarm toggles, filter updates,
    and telemetry snapshots from a web UI while fed blocks on the PortAudio callback thread.
    """

    def __init__(
        self,
        config: ZoneConfig,
        samplerate: int,
        *,
        highpass_enabled: bool = False,
        highpass_hz: float = 200.0,
        adaptive_floor_enabled: bool = False,
        min_snr_db: float = 10.0,
        analysis_window_seconds: float = 0.85,
        ignore_cooldown_seconds: float = 1.5,
    ) -> None:
        self.config = config
        self.samplerate = samplerate
        self._lock = threading.Lock()

        self._pre_target_frames = int(round(config.pre_trigger_seconds * samplerate))
        self._post_target_frames = max(1, int(round(config.post_trigger_seconds * samplerate)))
        self._max_clip_frames = max(
            self._post_target_frames,
            int(round(config.max_clip_seconds * samplerate)),
        )

        self._pre_buffer: deque[np.ndarray] = deque()
        self._pre_frames: int = 0

        self.threshold_db: float = max(-120.0, min(0.0, float(config.threshold_db)))
        self.armed: bool = bool(config.armed)
        self.sensor_mode: str = str(config.sensor_mode)
        self.device_index: Optional[int] = None
        self.device_name: Optional[str] = None
        self.state: ZoneState = ZoneState.IDLE
        self.last_rms_db: float = -240.0
        self.last_peak_db: float = -240.0

        # DSP high-pass & adaptive ambient noise floor
        self._base_highpass_enabled: bool = bool(highpass_enabled)
        self._base_highpass_hz: float = float(highpass_hz)
        self._highpass = HighPassFilter(
            samplerate=samplerate,
            cutoff_hz=self._effective_highpass_hz_locked(),
            enabled=highpass_enabled,
        )
        self._adaptive_floor_enabled: bool = bool(adaptive_floor_enabled)
        self._min_snr_db: float = float(min_snr_db)
        self._ambient_db: Optional[float] = None

        # Multi-hit burst tracking for `contact_tamper` piezo mode (frame-based for deterministic testing)
        self._processed_frames: int = 0
        self._tamper_window_frames: int = max(
            1, int(round(CONTACT_TAMPER_WINDOW_SECONDS * samplerate))
        )
        self._hit_refractory_frames: int = max(
            1, int(round(CONTACT_HIT_REFRACTORY_SECONDS * samplerate))
        )
        self._contact_hit_frames: deque[int] = deque()
        self._last_contact_hit_frame: int = -self._hit_refractory_frames * 2

        # Two-stage AI verification state
        self._analysis_target_frames: int = max(
            1,
            min(
                self._post_target_frames,
                int(round(analysis_window_seconds * samplerate)),
            ),
        )
        self._analysis_pre_context_frames: int = int(round(0.25 * samplerate))
        self._ignore_cooldown_frames_default: int = max(
            0, int(round(ignore_cooldown_seconds * samplerate))
        )
        self._ignore_cooldown_remaining: int = 0

        self._analysis_token: int = 0
        self._analysis_dispatched: bool = False
        self._analysis_post_frames: int = 0
        self._analysis_chunks: list[np.ndarray] = []
        self._pending_analysis_request: Optional[AnalysisRequest] = None
        self.last_classification: Optional[dict[str, Any]] = None

        self._clip_chunks: list[np.ndarray] = []
        self._clip_frames: int = 0
        self._post_remaining_frames: int = 0
        self._triggered_at: Optional[datetime] = None
        self._trigger_rms_db: float = -240.0
        self._trigger_peak_db: float = -240.0
        self._trigger_threshold_db: float = self.threshold_db
        self._clip_max_rms_db: float = -240.0
        self._clip_peak_db: float = -240.0

    def _is_contact_mode_locked(self) -> bool:
        return self.sensor_mode in ("contact", "contact_tamper")

    def _effective_highpass_hz_locked(self) -> float:
        if self._is_contact_mode_locked():
            return max(self._base_highpass_hz, CONTACT_MIN_HIGHPASS_HZ)
        return self._base_highpass_hz

    def configure_dsp(
        self,
        *,
        highpass_enabled: Optional[bool] = None,
        highpass_hz: Optional[float] = None,
        adaptive_floor_enabled: Optional[bool] = None,
        min_snr_db: Optional[float] = None,
        analysis_window_seconds: Optional[float] = None,
        ignore_cooldown_seconds: Optional[float] = None,
    ) -> None:
        """Update DSP high-pass, adaptive noise floor, and analysis window live."""
        with self._lock:
            if highpass_enabled is not None:
                self._base_highpass_enabled = bool(highpass_enabled)
            if highpass_hz is not None:
                self._base_highpass_hz = float(highpass_hz)
            if highpass_enabled is not None or highpass_hz is not None:
                self._highpass.configure(
                    cutoff_hz=self._effective_highpass_hz_locked(),
                    enabled=self._base_highpass_enabled,
                )
                self._ambient_db = None  # Re-baseline floor when filter changes
            if adaptive_floor_enabled is not None:
                self._adaptive_floor_enabled = bool(adaptive_floor_enabled)
            if min_snr_db is not None:
                self._min_snr_db = max(0.0, min(40.0, float(min_snr_db)))
            if analysis_window_seconds is not None:
                self._analysis_target_frames = max(
                    1,
                    min(
                        self._post_target_frames,
                        int(round(float(analysis_window_seconds) * self.samplerate)),
                    ),
                )
            if ignore_cooldown_seconds is not None:
                self._ignore_cooldown_frames_default = max(
                    0, int(round(float(ignore_cooldown_seconds) * self.samplerate))
                )

    def set_sensor_mode(self, mode: str) -> str:
        """Switch zone sensor mode live ('microphone', 'contact', or 'contact_tamper')."""
        if mode not in VALID_SENSOR_MODES:
            raise ValueError(f"sensor_mode must be one of {VALID_SENSOR_MODES}, got {mode!r}")
        with self._lock:
            if mode != self.sensor_mode:
                self.sensor_mode = mode
                self.config.sensor_mode = mode
                self._highpass.configure(
                    cutoff_hz=self._effective_highpass_hz_locked(),
                    enabled=self._base_highpass_enabled,
                )
                self._ambient_db = None  # Re-baseline floor for RMS vs Peak metric
                self._contact_hit_frames.clear()
                if self.state is ZoneState.ANALYZING and self._is_contact_mode_locked():
                    self._discard_active_clip()
            return self.sensor_mode

    def _effective_threshold_locked(self) -> float:
        if not self._adaptive_floor_enabled or self._ambient_db is None:
            return self.threshold_db
        return min(0.0, max(self.threshold_db, self._ambient_db + self._min_snr_db))

    @property
    def ambient_db(self) -> Optional[float]:
        with self._lock:
            return self._ambient_db

    def reset_ambient_floor(self) -> None:
        """Explicitly clear the adaptive ambient noise floor so it re-baselines cleanly."""
        with self._lock:
            self._ambient_db = None

    @property
    def effective_threshold_db(self) -> float:
        with self._lock:
            return self._effective_threshold_locked()

    def set_threshold(self, threshold_db: float) -> float:
        """Update trigger threshold in dBFS live (clamped to [-120.0, 0.0])."""
        clamped = max(-120.0, min(0.0, float(threshold_db)))
        with self._lock:
            self.threshold_db = clamped
            self.config.threshold_db = clamped
        return clamped

    def set_armed(self, armed: bool) -> Optional[ClipData]:
        """Arm or disarm this zone live.

        If disarmed while currently RECORDING, finalizes and returns the active clip
        so it can be saved cleanly. If disarmed while ANALYZING, discards the unverified clip.
        """
        with self._lock:
            self.armed = bool(armed)
            self.config.armed = self.armed
            if not self.armed:
                if self.state is ZoneState.RECORDING and self._clip_chunks:
                    return self._finalize_clip()
                if self.state is ZoneState.ANALYZING:
                    self._discard_active_clip()
            return None

    def set_device_info(self, index: Optional[int], name: Optional[str]) -> None:
        with self._lock:
            self.device_index = index
            self.device_name = name

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable telemetry snapshot for UI streaming."""
        with self._lock:
            eff_thresh = self._effective_threshold_locked()
            is_contact = self._is_contact_mode_locked()
            return {
                "slug": self.config.slug,
                "name": self.config.name,
                "channel_index": self.config.channel_index,
                "input_number": self.config.channel_index + 1,
                "source_type": self.config.source_type,
                "device_index": self.device_index,
                "device_name": self.device_name,
                "sensor_mode": self.sensor_mode,
                "detection_metric": "PEAK" if is_contact else "RMS",
                "rms_db": round(self.last_rms_db, 2),
                "peak_db": round(self.last_peak_db, 2),
                "threshold_db": round(self.threshold_db, 2),
                "effective_threshold_db": round(eff_thresh, 2),
                "ambient_db": round(self._ambient_db, 2) if self._ambient_db is not None else None,
                "armed": self.armed,
                "state": self.state.value,
                "last_classification": self.last_classification,
            }

    def pop_pending_analysis(self) -> Optional[AnalysisRequest]:
        """Pop any ready AI classification request produced by process_block()."""
        with self._lock:
            req = self._pending_analysis_request
            self._pending_analysis_request = None
            return req

    def confirm_threat(
        self,
        token: int,
        *,
        label: str,
        category: str,
        confidence: float,
        top_classes: tuple[tuple[str, float], ...] = (),
        event_id: str = "",
        now: Optional[datetime] = None,
    ) -> Optional[ZoneEvent]:
        """Promote an ANALYZING zone to confirmed RECORDING and return an ALERT event."""
        with self._lock:
            if self.state is not ZoneState.ANALYZING or self._analysis_token != token:
                return None
            self.state = ZoneState.RECORDING
            self._analysis_chunks = []
            self._analysis_dispatched = False
            ts = now or self._triggered_at or datetime.now()
            self.last_classification = {
                "decision": "TRIGGERED",
                "label": label,
                "category": category,
                "confidence": round(confidence, 3),
                "timestamp": ts.isoformat(timespec="milliseconds"),
                "event_id": event_id,
            }
            return ZoneEvent(
                kind="ALERT",
                zone_name=self.config.name,
                zone_slug=self.config.slug,
                channel_index=self.config.channel_index,
                timestamp=ts,
                rms_db=self._clip_max_rms_db,
                peak_db=self._clip_peak_db,
                threshold_db=self._trigger_threshold_db,
                reason=f"smart_filter:{category}",
                classification_label=label,
                classification_category=category,
                classification_confidence=confidence,
                top_classes=top_classes,
                event_id=event_id,
            )

    def reject_as_noise(
        self,
        token: int,
        *,
        label: str,
        category: str,
        confidence: float,
        top_classes: tuple[tuple[str, float], ...] = (),
        event_id: str = "",
        discard_clip: bool = True,
        now: Optional[datetime] = None,
    ) -> Optional[ZoneEvent]:
        """Mark an ANALYZING event as benign street/background noise.

        When `discard_clip` is True, cancels the recording and enters a short ignore cooldown
        to avoid spamming repeated alerts for a single passing vehicle. When False, allows
        the WAV clip to finish recording without triggering the audible siren.
        """
        with self._lock:
            if self.state is not ZoneState.ANALYZING or self._analysis_token != token:
                return None
            ts = now or self._triggered_at or datetime.now()
            event = ZoneEvent(
                kind="IGNORED",
                zone_name=self.config.name,
                zone_slug=self.config.slug,
                channel_index=self.config.channel_index,
                timestamp=ts,
                rms_db=self._clip_max_rms_db,
                peak_db=self._clip_peak_db,
                threshold_db=self._trigger_threshold_db,
                reason=f"filtered:{category}",
                classification_label=label,
                classification_category=category,
                classification_confidence=confidence,
                top_classes=top_classes,
                event_id=event_id,
            )
            self.last_classification = {
                "decision": "IGNORED",
                "label": label,
                "category": category,
                "confidence": round(confidence, 3),
                "timestamp": ts.isoformat(timespec="milliseconds"),
                "event_id": event_id,
            }
            if discard_clip:
                self._discard_active_clip()
                self._ignore_cooldown_remaining = self._ignore_cooldown_frames_default
            else:
                self.state = ZoneState.RECORDING
                self._analysis_chunks = []
                self._analysis_dispatched = False
            return event

    def process_block(
        self,
        block: np.ndarray,
        now: Optional[datetime] = None,
        suppress_triggers: bool = False,
        require_classification: bool = False,
    ) -> tuple[list[ZoneEvent], Optional[ClipData]]:
        """Process a 1D float32 audio block for this zone.

        When `suppress_triggers` is True (e.g. while the audible siren is sounding or
        cooling down), new threshold triggers and recording extensions are suppressed
        so the alarm cannot cause a feedback loop.

        When `require_classification` is True, threshold crossings enter `ANALYZING`
        and queue an `AnalysisRequest` (retrievable via `pop_pending_analysis()`)
        once enough post-trigger audio has accumulated for AI sound classification.
        """
        if block.size == 0:
            return [], None

        timestamp = now or datetime.now()
        raw_mono = np.asarray(block, dtype=np.float32).reshape(-1).copy()
        # Reject non-finite audio blocks so NaN/Inf can never poison detection or ambient floor
        if not np.isfinite(raw_mono).all():
            return [], None

        events: list[ZoneEvent] = []
        completed_clip: Optional[ClipData] = None

        with self._lock:
            detect_mono = self._highpass.process(raw_mono)
            rms_db = calculate_rms_dbfs(detect_mono)
            peak_db = calculate_peak_dbfs(detect_mono)

            self.last_rms_db = rms_db
            self.last_peak_db = peak_db

            if not self.armed:
                if self.state is ZoneState.RECORDING and self._clip_chunks:
                    completed_clip = self._finalize_clip()
                elif self.state is ZoneState.ANALYZING:
                    self._discard_active_clip()
                self._push_pre_buffer(raw_mono)
                return events, completed_clip

            if self._ignore_cooldown_remaining > 0:
                self._ignore_cooldown_remaining = max(
                    0, self._ignore_cooldown_remaining - raw_mono.size
                )

            self._processed_frames += raw_mono.size
            is_contact = self._is_contact_mode_locked()
            detect_db = peak_db if is_contact else rms_db

            threshold = self._effective_threshold_locked()
            in_ignore_cooldown = self._ignore_cooldown_remaining > 0
            level_exceeded = (not suppress_triggers) and (not in_ignore_cooldown) and (detect_db >= threshold)

            # In `contact_tamper` mode, require 2 distinct impacts (>=120 ms apart) within 2.0 s
            # while IDLE so a single house thermal creak doesn't trigger an alarm.
            triggered = level_exceeded
            if is_contact and self.sensor_mode == "contact_tamper" and self.state is ZoneState.IDLE:
                cutoff_frame = self._processed_frames - self._tamper_window_frames
                while self._contact_hit_frames and self._contact_hit_frames[0] < cutoff_frame:
                    self._contact_hit_frames.popleft()
                if level_exceeded:
                    if (self._processed_frames - self._last_contact_hit_frame) >= self._hit_refractory_frames:
                        self._contact_hit_frames.append(self._processed_frames)
                        self._last_contact_hit_frame = self._processed_frames
                    triggered = len(self._contact_hit_frames) >= 2
                    if triggered:
                        self._contact_hit_frames.clear()
                else:
                    triggered = False

            # Contact/piezo sensors bypass airborne YAMNet classification for instant impact response
            use_ai_verification = require_classification and (not is_contact)

            if self.state is ZoneState.IDLE:
                if triggered:
                    if use_ai_verification:
                        self._start_analyzing(raw_mono, timestamp, rms_db, peak_db, threshold)
                        if self._analysis_post_frames >= self._analysis_target_frames:
                            self._queue_analysis_request(timestamp)
                    else:
                        self._start_recording(raw_mono, timestamp, rms_db, peak_db, threshold)
                        cls_label = ""
                        cls_cat = ""
                        reason = "threshold_exceeded"
                        if self.sensor_mode == "contact":
                            cls_label = "Piezo contact impact"
                            cls_cat = "contact_sensor"
                            reason = "contact_impact"
                        elif self.sensor_mode == "contact_tamper":
                            cls_label = "Repeated door/window tamper"
                            cls_cat = "contact_sensor"
                            reason = "contact_tamper"
                        events.append(
                            ZoneEvent(
                                kind="ALERT",
                                zone_name=self.config.name,
                                zone_slug=self.config.slug,
                                channel_index=self.config.channel_index,
                                timestamp=timestamp,
                                rms_db=rms_db,
                                peak_db=peak_db,
                                threshold_db=threshold,
                                reason=reason,
                                classification_label=cls_label,
                                classification_category=cls_cat,
                            )
                        )
                        if self._clip_frames >= self._max_clip_frames:
                            completed_clip = self._finalize_clip()
                            events.append(
                                ZoneEvent(
                                    kind="CLIP_END",
                                    zone_name=self.config.name,
                                    zone_slug=self.config.slug,
                                    channel_index=self.config.channel_index,
                                    timestamp=timestamp,
                                    rms_db=rms_db,
                                    peak_db=peak_db,
                                    threshold_db=threshold,
                                    reason="max_duration_reached",
                                )
                            )
                else:
                    if not suppress_triggers and not level_exceeded and detect_db > -180.0:
                        self._update_ambient_floor_locked(detect_db, raw_mono.size)
                    self._push_pre_buffer(raw_mono)
            elif self.state is ZoneState.ANALYZING:
                self._clip_chunks.append(raw_mono)
                self._clip_frames += raw_mono.size
                if rms_db > self._clip_max_rms_db:
                    self._clip_max_rms_db = rms_db
                if peak_db > self._clip_peak_db:
                    self._clip_peak_db = peak_db

                if triggered:
                    self._post_remaining_frames = self._post_target_frames
                else:
                    self._post_remaining_frames -= raw_mono.size

                if not self._analysis_dispatched:
                    self._analysis_chunks.append(raw_mono)
                    self._analysis_post_frames += raw_mono.size
                    if self._analysis_post_frames >= self._analysis_target_frames:
                        self._queue_analysis_request(timestamp)

                # Safety guard: if max duration hits while still waiting on classification
                if self._clip_frames >= self._max_clip_frames:
                    completed_clip = self._finalize_clip()
            else:
                # Currently RECORDING
                self._clip_chunks.append(raw_mono)
                self._clip_frames += raw_mono.size
                if rms_db > self._clip_max_rms_db:
                    self._clip_max_rms_db = rms_db
                if peak_db > self._clip_peak_db:
                    self._clip_peak_db = peak_db

                if triggered:
                    self._post_remaining_frames = self._post_target_frames
                else:
                    self._post_remaining_frames -= raw_mono.size

                reason = ""
                if self._clip_frames >= self._max_clip_frames:
                    reason = "max_duration_reached"
                elif self._post_remaining_frames <= 0:
                    reason = "post_trigger_complete"

                if reason:
                    completed_clip = self._finalize_clip()
                    events.append(
                        ZoneEvent(
                            kind="CLIP_END",
                            zone_name=self.config.name,
                            zone_slug=self.config.slug,
                            channel_index=self.config.channel_index,
                            timestamp=timestamp,
                            rms_db=rms_db,
                            peak_db=peak_db,
                            threshold_db=threshold,
                            reason=reason,
                        )
                    )

        return events, completed_clip

    def flush(self) -> Optional[ClipData]:
        """Finalize any in-progress confirmed recording (e.g. during graceful shutdown)."""
        with self._lock:
            if self.state is ZoneState.RECORDING and self._clip_chunks:
                return self._finalize_clip()
            if self.state is ZoneState.ANALYZING:
                self._discard_active_clip()
            return None

    def _update_ambient_floor_locked(self, rms_db: float, frames: int) -> None:
        dt = float(frames) / float(self.samplerate)
        if self._ambient_db is None:
            self._ambient_db = rms_db
            return
        # Track quieter conditions faster (~3s) and rising ambient noise slowly (~10s)
        tau = 3.0 if rms_db < self._ambient_db else 10.0
        alpha = min(1.0, dt / tau)
        self._ambient_db = (1.0 - alpha) * self._ambient_db + alpha * rms_db

    def _push_pre_buffer(self, mono: np.ndarray) -> None:
        if self._pre_target_frames <= 0:
            return
        self._pre_buffer.append(mono)
        self._pre_frames += mono.size
        while self._pre_buffer and (self._pre_frames - self._pre_buffer[0].size) >= self._pre_target_frames:
            dropped = self._pre_buffer.popleft()
            self._pre_frames -= dropped.size

    def _snapshot_pre_buffer(self) -> list[np.ndarray]:
        if self._pre_target_frames <= 0 or not self._pre_buffer:
            return []
        combined = np.concatenate(list(self._pre_buffer))
        if combined.size > self._pre_target_frames:
            combined = combined[-self._pre_target_frames :]
        return [combined]

    def _start_analyzing(
        self,
        trigger_block: np.ndarray,
        timestamp: datetime,
        rms_db: float,
        peak_db: float,
        threshold_db: float,
    ) -> None:
        pre_chunks = self._snapshot_pre_buffer()
        self._clip_chunks = [*pre_chunks, trigger_block]
        self._clip_frames = sum(chunk.size for chunk in self._clip_chunks)
        self._pre_buffer.clear()
        self._pre_frames = 0

        analysis_prefix: list[np.ndarray] = []
        if pre_chunks and self._analysis_pre_context_frames > 0:
            pre_arr = pre_chunks[0]
            analysis_prefix = [pre_arr[-self._analysis_pre_context_frames :].copy()]
        self._analysis_token += 1
        self._analysis_dispatched = False
        self._analysis_chunks = [*analysis_prefix, trigger_block]
        self._analysis_post_frames = trigger_block.size
        self._pending_analysis_request = None

        self.state = ZoneState.ANALYZING
        self._triggered_at = timestamp
        self._trigger_rms_db = rms_db
        self._trigger_peak_db = peak_db
        self._trigger_threshold_db = threshold_db
        self._clip_max_rms_db = rms_db
        self._clip_peak_db = peak_db
        self._post_remaining_frames = self._post_target_frames

    def _queue_analysis_request(self, timestamp: datetime) -> None:
        self._analysis_dispatched = True
        samples = np.concatenate(self._analysis_chunks) if self._analysis_chunks else np.zeros(0, dtype=np.float32)
        self._analysis_chunks = []
        self._pending_analysis_request = AnalysisRequest(
            token=self._analysis_token,
            zone_slug=self.config.slug,
            zone_name=self.config.name,
            channel_index=self.config.channel_index,
            samplerate=self.samplerate,
            timestamp=self._triggered_at or timestamp,
            rms_db=self._clip_max_rms_db,
            peak_db=self._clip_peak_db,
            threshold_db=self._trigger_threshold_db,
            samples=samples,
        )

    def _start_recording(
        self,
        trigger_block: np.ndarray,
        timestamp: datetime,
        rms_db: float,
        peak_db: float,
        threshold_db: float,
    ) -> None:
        pre_chunks = self._snapshot_pre_buffer()
        self._clip_chunks = [*pre_chunks, trigger_block]
        self._clip_frames = sum(chunk.size for chunk in self._clip_chunks)
        self._pre_buffer.clear()
        self._pre_frames = 0

        self.state = ZoneState.RECORDING
        self._triggered_at = timestamp
        self._trigger_rms_db = rms_db
        self._trigger_peak_db = peak_db
        self._trigger_threshold_db = threshold_db
        self._clip_max_rms_db = rms_db
        self._clip_peak_db = peak_db
        self._post_remaining_frames = self._post_target_frames

    def _discard_active_clip(self) -> None:
        if self._clip_chunks and self._pre_target_frames > 0:
            combined = np.concatenate(self._clip_chunks)
            if combined.size > 0:
                tail = combined[-self._pre_target_frames :].copy()
                self._pre_buffer.clear()
                self._pre_buffer.append(tail)
                self._pre_frames = tail.size
        self._clip_chunks = []
        self._clip_frames = 0
        self._post_remaining_frames = 0
        self._triggered_at = None
        self._analysis_chunks = []
        self._analysis_dispatched = False
        self._pending_analysis_request = None
        self.state = ZoneState.IDLE

    def _finalize_clip(self) -> ClipData:
        samples = np.concatenate(self._clip_chunks)
        clip = ClipData(
            zone_name=self.config.name,
            zone_slug=self.config.slug,
            channel_index=self.config.channel_index,
            samplerate=self.samplerate,
            triggered_at=self._triggered_at or datetime.now(),
            trigger_rms_db=self._trigger_rms_db,
            max_rms_db=self._clip_max_rms_db,
            peak_db=self._clip_peak_db,
            samples=samples,
        )

        # Preserve tail in pre-buffer so immediate re-triggers keep context
        self._pre_buffer.clear()
        self._pre_frames = 0
        if self._pre_target_frames > 0 and samples.size > 0:
            tail = samples[-self._pre_target_frames :].copy()
            self._pre_buffer.append(tail)
            self._pre_frames = tail.size

        self._clip_chunks = []
        self._clip_frames = 0
        self._post_remaining_frames = 0
        self._triggered_at = None
        self._analysis_chunks = []
        self._analysis_dispatched = False
        self._pending_analysis_request = None
        self.state = ZoneState.IDLE
        return clip
