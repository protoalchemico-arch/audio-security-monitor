"""Main audio capture engine supporting multi-channel and multi-device monitoring."""

from __future__ import annotations

import contextlib
import ctypes
import logging
import queue
import re
import secrets
import sys
import threading
import time
from datetime import datetime
from typing import Any, Callable, Iterator, Optional

import numpy as np
import sounddevice as sd

from .classifier import SMART_FILTER_CONFIG_SCHEMA, SoundClassifier
from .config import MAX_CHANNEL_INDEX, VALID_SENSOR_MODES, MonitorConfig, ZoneConfig
from .console import ConsoleReporter
from .device import DeviceSelection, resolve_input_device
from .notifier import AlertNotifier
from .recorder import ClipWriter, SavedClip
from .settings import NotifierConfig, SecurityModeConfig, validate_hhmm, validate_pin_format
from .siren import SirenController
from .zone import AnalysisRequest, ZoneEvent, ZoneMonitor

MAX_REMOTE_ZONES: int = 16
MAX_TOTAL_ZONES: int = 64
MAX_REMOTE_CHUNK_SAMPLES: int = 32768
MAX_LISTEN_SUBS_PER_ZONE: int = 8
_logger = logging.getLogger(__name__)


@contextlib.contextmanager
def _windows_com_scope() -> Iterator[None]:
    """Initialize Windows COM on worker threads so PortAudio WASAPI callbacks succeed."""
    if sys.platform != "win32":
        yield
        return
    should_uninit = False
    try:
        ole32 = ctypes.windll.ole32
        ole32.CoInitializeEx.restype = ctypes.c_long
        hr = ole32.CoInitializeEx(None, 0)  # COINIT_MULTITHREADED
        should_uninit = hr in (0, 1)  # S_OK or S_FALSE
    except Exception:
        should_uninit = False
    try:
        yield
    finally:
        if should_uninit:
            try:
                ctypes.windll.ole32.CoUninitialize()
            except Exception:
                pass


def _slugify(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")
    return cleaned or "zone"


class AudioSecurityMonitor:
    """Runs real-time multi-zone audio security monitoring across one or more audio interfaces."""

    def __init__(
        self,
        config: MonitorConfig,
        reporter: Optional[ConsoleReporter] = None,
        on_event: Optional[Callable[[ZoneEvent], None]] = None,
        on_saved: Optional[Callable[[SavedClip], None]] = None,
        on_siren_change: Optional[Callable[[dict[str, Any]], None]] = None,
        on_smart_filter_change: Optional[Callable[[dict[str, Any]], None]] = None,
        siren: Optional[SirenController] = None,
        classifier: Optional[SoundClassifier] = None,
        security_config: Optional[SecurityModeConfig] = None,
        notifier: Optional[AlertNotifier] = None,
    ) -> None:
        self.config = config
        self.reporter = reporter or ConsoleReporter(show_meter=config.show_meter)
        self._on_event_cb = on_event
        self._on_saved_cb = on_saved
        self._on_smart_filter_change_cb = on_smart_filter_change

        self.siren = siren or SirenController(
            config=config.siren,
            on_state_change=on_siren_change,
        )
        self.classifier = classifier or SoundClassifier(config=config.smart_filter)
        self.security = security_config or SecurityModeConfig()
        self.notifier = notifier or AlertNotifier(NotifierConfig())

        # Security mode countdowns (exit/entry delay) and schedule state
        self._sec_lock = threading.Lock()
        self._exit_deadline: float = 0.0
        self._exit_target_mode: Optional[str] = None
        self._entry_deadline: float = 0.0
        self._entry_reason: str = ""
        self._last_schedule_minute: str = ""

        # Live listen-in audio subscribers: slug -> {sub_id: Queue[tuple[np.ndarray, int]]}
        self._listen_lock = threading.Lock()
        self._listen_subs: dict[str, dict[str, queue.Queue[tuple[np.ndarray, int]]]] = {}

        self.device: Optional[DeviceSelection] = None
        self.active_devices: list[DeviceSelection] = []
        self._zones_lock = threading.Lock()
        self.zones: list[ZoneMonitor] = [
            self._build_zone_monitor(z, samplerate=config.samplerate) for z in config.zones
        ]
        self.input_overflows: int = 0
        self.dropped_events: int = 0
        self.dropped_analyses: int = 0
        self.total_frames: int = 0
        self.running: bool = False
        self.last_error: Optional[str] = None

        self._stop_event = threading.Event()
        self._bg_thread: Optional[threading.Thread] = None
        self._event_queue: queue.Queue[ZoneEvent] = queue.Queue(maxsize=256)
        self._analysis_queue: queue.Queue[AnalysisRequest] = queue.Queue(maxsize=64)
        self._channel_warned: set[str] = set()
        self._writer = ClipWriter(
            recordings_dir=config.recordings_dir,
            on_saved=self._on_clip_saved,
            on_error=self.reporter.report_error,
        )

        # Dedicated engine-owned daemon threads so ONNX inference and entry/exit/schedule timers
        # never block the monitor loop and still fire in remote-only / headless deployments.
        self._inference_thread = threading.Thread(
            target=self._inference_worker,
            name="yamnet-inference-worker",
            daemon=True,
        )
        self._inference_thread.start()

        self._timer_thread = threading.Thread(
            target=self._timer_worker,
            name="security-timer-worker",
            daemon=True,
        )
        self._timer_thread.start()

    def _build_zone_monitor(self, zcfg: ZoneConfig, samplerate: int) -> ZoneMonitor:
        sf = self.classifier.get_config()
        return ZoneMonitor(
            zcfg,
            samplerate=samplerate,
            highpass_enabled=sf.highpass_enabled,
            highpass_hz=sf.highpass_hz,
            adaptive_floor_enabled=sf.adaptive_floor_enabled,
            min_snr_db=sf.min_snr_db,
            analysis_window_seconds=sf.analysis_window_seconds,
            ignore_cooldown_seconds=sf.ignore_cooldown_seconds,
        )

    @property
    def saved_clips(self) -> list[SavedClip]:
        return list(self._writer.saved_clips)

    def _find_zone(self, slug: str) -> ZoneMonitor:
        with self._zones_lock:
            for zm in self.zones:
                if zm.config.slug == slug:
                    return zm
        raise KeyError(f"Unknown zone '{slug}'")

    def get_zones_snapshot(self) -> list[dict[str, Any]]:
        """Return live telemetry snapshots for all configured zones."""
        with self._zones_lock:
            zones_copy = list(self.zones)
        return [zm.snapshot() for zm in zones_copy]

    def set_zone_threshold(self, slug: str, threshold_db: float) -> dict[str, Any]:
        """Adjust a zone's trigger threshold in dBFS live."""
        zm = self._find_zone(slug)
        zm.set_threshold(threshold_db)
        return zm.snapshot()

    def set_zone_armed(self, slug: str, armed: bool) -> dict[str, Any]:
        """Arm or disarm a zone live, flushing any active recording if disarmed."""
        zm = self._find_zone(slug)
        partial = zm.set_armed(armed)
        if partial is not None:
            self._writer.enqueue(partial)
        return zm.snapshot()

    def set_zone_sensor_mode(self, slug: str, mode: str) -> dict[str, Any]:
        """Switch a zone between Room Mic (AI) and Piezo Contact sensor modes live."""
        if mode not in VALID_SENSOR_MODES:
            raise ValueError(f"sensor_mode must be one of {VALID_SENSOR_MODES}, got {mode!r}")
        zm = self._find_zone(slug)
        zm.set_sensor_mode(mode)
        return zm.snapshot()

    def reset_zone_ambient_floor(self, slug: str) -> dict[str, Any]:
        """Explicitly reset a zone's adaptive ambient noise floor."""
        zm = self._find_zone(slug)
        zm.reset_ambient_floor()
        return zm.snapshot()

    def add_zone(
        self,
        *,
        name: str,
        channel_index: int,
        device: Optional[str | int] = None,
        threshold_db: float = -35.0,
        sensor_mode: str = "microphone",
        armed: bool = True,
        slug: Optional[str] = None,
    ) -> dict[str, Any]:
        """Add a new monitoring zone (on the primary device or any additional audio device)."""
        clean_ch = int(channel_index)
        if clean_ch < 0 or clean_ch > MAX_CHANNEL_INDEX:
            raise ValueError(f"channel_index must be in [0, {MAX_CHANNEL_INDEX}], got {clean_ch}")
        if sensor_mode not in VALID_SENSOR_MODES:
            raise ValueError(f"sensor_mode must be one of {VALID_SENSOR_MODES}, got {sensor_mode!r}")
        clamped_thresh = max(-120.0, min(0.0, float(threshold_db)))
        clean_name = (str(name or "").strip()[:64]) or f"Zone {len(self.zones) + 1}"
        with self._zones_lock:
            if len(self.zones) >= MAX_TOTAL_ZONES:
                raise ValueError(f"Maximum of {MAX_TOTAL_ZONES} monitoring zones reached.")
            existing_slugs = {zm.config.slug for zm in self.zones}
            base_slug = _slugify((slug or clean_name)[:64])
            unique_slug = base_slug
            suffix = 2
            while unique_slug in existing_slugs:
                unique_slug = f"{base_slug}_{suffix}"
                suffix += 1

            template = self.zones[0].config if self.zones else ZoneConfig(
                name="Zone 1", slug="zone1", channel_index=0
            )
            zcfg = ZoneConfig(
                name=clean_name,
                slug=unique_slug,
                channel_index=clean_ch,
                device=device,
                threshold_db=clamped_thresh,
                armed=bool(armed),
                sensor_mode=sensor_mode,
                pre_trigger_seconds=template.pre_trigger_seconds,
                post_trigger_seconds=template.post_trigger_seconds,
                max_clip_seconds=template.max_clip_seconds,
            )
            zm = self._build_zone_monitor(zcfg, samplerate=self.config.samplerate)
            self.zones.append(zm)
            self.config.zones = tuple(item.config for item in self.zones)
        return zm.snapshot()

    def remove_zone(self, slug: str) -> dict[str, Any]:
        """Remove a monitoring zone (must keep at least 1 active zone) and clean up listeners."""
        with self._zones_lock:
            if len(self.zones) <= 1:
                raise ValueError("Cannot remove the last remaining monitoring zone.")
            target_idx = None
            for idx, zm in enumerate(self.zones):
                if zm.config.slug == slug:
                    target_idx = idx
                    break
            if target_idx is None:
                raise KeyError(f"Unknown zone '{slug}'")
            removed = self.zones.pop(target_idx)
            self.config.zones = tuple(item.config for item in self.zones)
            partial = removed.flush()
            if partial is not None:
                self._writer.enqueue(partial)

        with self._listen_lock:
            self._listen_subs.pop(slug, None)
        return removed.snapshot()

    def register_remote_zone(
        self,
        *,
        name: str,
        samplerate: int = 16000,
        sensor_mode: str = "microphone",
        threshold_db: float = -35.0,
        device_label: str = "Phone Mic (Wi-Fi)",
        slug: Optional[str] = None,
    ) -> dict[str, Any]:
        """Register a wireless WebSocket microphone zone without restarting PortAudio streams."""
        if sensor_mode not in VALID_SENSOR_MODES:
            raise ValueError(f"sensor_mode must be one of {VALID_SENSOR_MODES}, got {sensor_mode!r}")
        clean_name = (str(name or "").strip()[:64]) or "Phone Mic"
        clean_label = (str(device_label or "").strip()[:64]) or "Phone Mic (Wi-Fi)"
        clamped_thresh = max(-120.0, min(0.0, float(threshold_db)))
        sr = max(8000, min(96000, int(samplerate)))
        with self._zones_lock:
            remote_count = sum(1 for zm in self.zones if zm.config.source_type == "remote")
            if remote_count >= MAX_REMOTE_ZONES:
                raise ValueError(f"Maximum of {MAX_REMOTE_ZONES} concurrent remote phone zones reached.")
            existing_slugs = {zm.config.slug for zm in self.zones}
            base_slug = _slugify((slug or clean_name)[:64])
            unique_slug = base_slug
            suffix = 2
            while unique_slug in existing_slugs:
                unique_slug = f"{base_slug}_{suffix}"
                suffix += 1

            template = self.zones[0].config if self.zones else ZoneConfig(
                name="Zone 1", slug="zone1", channel_index=0
            )
            zcfg = ZoneConfig(
                name=clean_name,
                slug=unique_slug,
                channel_index=0,
                device=None,
                source_type="remote",
                threshold_db=clamped_thresh,
                armed=True,
                sensor_mode=sensor_mode,
                pre_trigger_seconds=template.pre_trigger_seconds,
                post_trigger_seconds=template.post_trigger_seconds,
                max_clip_seconds=template.max_clip_seconds,
            )
            zm = self._build_zone_monitor(zcfg, samplerate=sr)
            zm.set_device_info(None, clean_label)
            self.zones.append(zm)
            self.config.zones = tuple(item.config for item in self.zones)

        self._writer.ensure_running()
        return zm.snapshot()

    def unregister_remote_zone(self, slug: str) -> Optional[dict[str, Any]]:
        """Remove a disconnected remote zone, flush any active clip, and clean up listeners."""
        removed: Optional[ZoneMonitor] = None
        with self._zones_lock:
            for idx, zm in enumerate(self.zones):
                if zm.config.slug == slug and zm.config.source_type == "remote":
                    removed = self.zones.pop(idx)
                    self.config.zones = tuple(item.config for item in self.zones)
                    partial = removed.flush()
                    if partial is not None:
                        self._writer.enqueue(partial)
                    break
        if removed is None:
            return None
        with self._listen_lock:
            self._listen_subs.pop(slug, None)
        return removed.snapshot()

    def _enqueue_event(self, event: ZoneEvent) -> None:
        try:
            self._event_queue.put_nowait(event)
        except queue.Full:
            self.dropped_events += 1
            _logger.warning(
                "Event queue full (dropped_events=%d); dropped %s for %s",
                self.dropped_events,
                event.kind,
                event.zone_slug,
            )

    def _enqueue_analysis(self, zm: ZoneMonitor, req: AnalysisRequest) -> None:
        try:
            self._analysis_queue.put_nowait(req)
        except queue.Full:
            self.dropped_analyses += 1
            _logger.warning(
                "Analysis queue full (dropped_analyses=%d); fail-safe promoting %s to ALERT",
                self.dropped_analyses,
                req.zone_slug,
            )
            # Fail-safe: never leave zone stuck in ANALYZING or swallow an intrusion
            fallback = zm.confirm_threat(
                req.token,
                label="Analysis queue overflow (fail-safe)",
                category="unclassified",
                confidence=0.0,
            )
            if fallback is not None:
                self._enqueue_event(fallback)

    def feed_remote_audio(self, slug: str, samples: np.ndarray) -> Optional[dict[str, Any]]:
        """Validate and ingest a 1D float32 mono audio chunk streamed from a remote phone."""
        try:
            zm = self._find_zone(slug)
        except KeyError:
            return None

        arr = np.asarray(samples, dtype=np.float32)
        if arr.ndim != 1 or arr.size == 0:
            return zm.snapshot()
        if arr.size > MAX_REMOTE_CHUNK_SAMPLES:
            arr = arr[:MAX_REMOTE_CHUNK_SAMPLES]
        if not np.isfinite(arr).all():
            _logger.warning("Rejected non-finite remote audio chunk for %s", slug)
            return zm.snapshot()
        arr = np.clip(arr, -1.0, 1.0)

        suppressed = self.siren.is_trigger_suppressed()
        use_ai = self.classifier.ai_ready
        self._fanout_listen(zm.config.slug, arr, zm.samplerate)
        events, completed_clip = zm.process_block(
            arr,
            suppress_triggers=suppressed,
            require_classification=use_ai,
        )
        for event in events:
            self._enqueue_event(event)
        req = zm.pop_pending_analysis()
        if req is not None:
            self._enqueue_analysis(zm, req)
        if completed_clip is not None:
            self._writer.enqueue(completed_clip)

        # If local PortAudio loop isn't running, drain analyses & events directly
        if not self.running:
            self._drain_analyses()
            self._drain_events()
        return zm.snapshot()

    def update_smart_filter(self, **kwargs: Any) -> dict[str, Any]:
        """Update whitelisted smart DSP + AI filter settings live and propagate DSP changes."""
        filtered = {k: v for k, v in kwargs.items() if k in SMART_FILTER_CONFIG_SCHEMA and v is not None}
        unknown = [k for k in kwargs if k not in SMART_FILTER_CONFIG_SCHEMA]
        if unknown:
            raise ValueError(f"Unknown smart filter fields: {unknown}")
        snapshot = self.classifier.update_config(**filtered)
        sf = self.classifier.get_config()
        with self._zones_lock:
            zones_copy = list(self.zones)
        for zm in zones_copy:
            zm.configure_dsp(
                highpass_enabled=sf.highpass_enabled,
                highpass_hz=sf.highpass_hz,
                adaptive_floor_enabled=sf.adaptive_floor_enabled,
                min_snr_db=sf.min_snr_db,
                analysis_window_seconds=sf.analysis_window_seconds,
                ignore_cooldown_seconds=sf.ignore_cooldown_seconds,
            )
        if self._on_smart_filter_change_cb is not None:
            try:
                self._on_smart_filter_change_cb(snapshot)
            except Exception as exc:
                _logger.warning("Smart filter callback failed: %s", exc)
        return snapshot

    def subscribe_listen(self, slug: str) -> tuple[str, queue.Queue[tuple[np.ndarray, int]]]:
        """Subscribe to live mono float32 audio chunks for a zone (resampled off-callback)."""
        self._find_zone(slug)
        sub_id = secrets.token_urlsafe(16)
        q: queue.Queue[tuple[np.ndarray, int]] = queue.Queue(maxsize=24)
        with self._listen_lock:
            bucket = self._listen_subs.setdefault(slug, {})
            if len(bucket) >= MAX_LISTEN_SUBS_PER_ZONE:
                raise RuntimeError(f"Maximum of {MAX_LISTEN_SUBS_PER_ZONE} listen subscribers reached for {slug}.")
            bucket[sub_id] = q
        return sub_id, q

    def unsubscribe_listen(self, slug: str, sub_id: str) -> None:
        with self._listen_lock:
            bucket = self._listen_subs.get(slug)
            if bucket is not None:
                bucket.pop(sub_id, None)
                if not bucket:
                    self._listen_subs.pop(slug, None)

    def _fanout_listen(self, slug: str, samples: np.ndarray, samplerate: int) -> None:
        """Enqueue raw float32 chunk for listen-in subscribers (resampling happens off-callback)."""
        with self._listen_lock:
            bucket = self._listen_subs.get(slug)
            if not bucket:
                return
            queues = list(bucket.values())
        if samples.size == 0:
            return
        chunk = (np.asarray(samples, dtype=np.float32).copy(), int(samplerate))
        for q in queues:
            try:
                q.put_nowait(chunk)
            except queue.Full:
                try:
                    q.get_nowait()
                    q.put_nowait(chunk)
                except queue.Empty:
                    pass

    def get_security_snapshot(self, now: Optional[float] = None) -> dict[str, Any]:
        current = time.monotonic() if now is None else now
        with self._sec_lock:
            exit_rem = max(0.0, self._exit_deadline - current) if self._exit_deadline > 0 else 0.0
            entry_rem = max(0.0, self._entry_deadline - current) if self._entry_deadline > 0 else 0.0
            return {
                **self.security.to_dict(include_pin=False),
                "exit_countdown": round(exit_rem, 1),
                "exit_target_mode": self._exit_target_mode if exit_rem > 0 else None,
                "entry_countdown": round(entry_rem, 1),
                "pending_alarm": entry_rem > 0,
            }

    def _apply_preset_arms(self, mode: str) -> None:
        with self._zones_lock:
            zones_copy = list(self.zones)
        if mode == "DISARMED":
            for zm in zones_copy:
                partial = zm.set_armed(False)
                if partial is not None:
                    self._writer.enqueue(partial)
        elif mode == "AWAY":
            for zm in zones_copy:
                zm.set_armed(True)
        elif mode == "NIGHT":
            has_contact = any(zm.sensor_mode in ("contact", "contact_tamper") for zm in zones_copy)
            primary_slug = next(
                (zm.config.slug for zm in zones_copy if zm.config.slug == "zone1"),
                zones_copy[0].config.slug if zones_copy else "",
            )
            for zm in zones_copy:
                is_contact = zm.sensor_mode in ("contact", "contact_tamper")
                is_primary = zm.config.slug == primary_slug
                should_arm = (is_contact or is_primary) if has_contact else is_primary
                partial = zm.set_armed(should_arm)
                if partial is not None:
                    self._writer.enqueue(partial)

    def set_security_mode(self, mode: str, *, pin: str = "") -> dict[str, Any]:
        """Switch security preset (AWAY, NIGHT, DISARMED) atomically with mandatory PIN to disarm."""
        target = mode.upper()
        if target not in ("AWAY", "NIGHT", "DISARMED"):
            raise ValueError(f"Unsupported security mode: {mode!r}")

        with self._sec_lock:
            if target == "DISARMED":
                if not self.security.has_pin():
                    raise PermissionError(
                        "Cannot disarm: no security PIN is configured. Set a PIN first."
                    )
                if not self.security.check_pin(pin):
                    raise PermissionError("Invalid security PIN.")

            self._entry_deadline = 0.0
            self._entry_reason = ""
            self._exit_deadline = 0.0
            self._exit_target_mode = None

            if target == "DISARMED":
                self.security.mode = "DISARMED"
                self.siren.stop()
                self._apply_preset_arms("DISARMED")
            elif self.security.exit_delay_seconds > 0 and self.security.mode == "DISARMED":
                self._exit_deadline = time.monotonic() + float(self.security.exit_delay_seconds)
                self._exit_target_mode = target
            else:
                self.security.mode = target
                self._apply_preset_arms(target)
        return self.get_security_snapshot()

    def update_security_config(
        self,
        *,
        exit_delay_seconds: Optional[int] = None,
        entry_delay_seconds: Optional[int] = None,
        pin_code: Optional[str] = None,
        current_pin: Optional[str] = None,
        schedule_enabled: Optional[bool] = None,
        schedule_arm_time: Optional[str] = None,
        schedule_disarm_time: Optional[str] = None,
        schedule_mode: Optional[str] = None,
    ) -> dict[str, Any]:
        # Validate schedule times before acquiring lock
        clean_arm_time = (
            validate_hhmm(schedule_arm_time, "schedule_arm_time")
            if schedule_arm_time is not None
            else None
        )
        clean_disarm_time = (
            validate_hhmm(schedule_disarm_time, "schedule_disarm_time")
            if schedule_disarm_time is not None
            else None
        )

        with self._sec_lock:
            if pin_code is not None:
                if self.security.has_pin():
                    if not current_pin or not self.security.check_pin(current_pin):
                        raise PermissionError("Current PIN is required to change the security PIN.")
                validated_pin = validate_pin_format(pin_code)
                self.security.set_pin(validated_pin)

            if exit_delay_seconds is not None:
                self.security.exit_delay_seconds = max(0, min(120, int(exit_delay_seconds)))
            if entry_delay_seconds is not None:
                self.security.entry_delay_seconds = max(0, min(120, int(entry_delay_seconds)))
            if schedule_enabled is not None:
                self.security.schedule_enabled = bool(schedule_enabled)
            if clean_arm_time is not None:
                self.security.schedule_arm_time = clean_arm_time
            if clean_disarm_time is not None:
                self.security.schedule_disarm_time = clean_disarm_time
            if schedule_mode is not None and schedule_mode in ("AWAY", "NIGHT"):
                self.security.schedule_mode = schedule_mode
        return self.get_security_snapshot()

    def _tick_security_timers(self) -> None:
        now_mono = time.monotonic()
        arm_target: Optional[str] = None
        fire_entry_reason: Optional[str] = None
        sched_target: Optional[str] = None

        with self._sec_lock:
            if self._exit_deadline > 0 and now_mono >= self._exit_deadline:
                arm_target = self._exit_target_mode or "AWAY"
                self.security.mode = arm_target
                self._exit_deadline = 0.0
                self._exit_target_mode = None

            if self._entry_deadline > 0 and now_mono >= self._entry_deadline:
                fire_entry_reason = self._entry_reason or "entry_delay_expired"
                self._entry_deadline = 0.0
                self._entry_reason = ""

            if self.security.schedule_enabled:
                hhmm = datetime.now().strftime("%H:%M")
                if hhmm != self._last_schedule_minute:
                    if hhmm == self.security.schedule_arm_time:
                        self._last_schedule_minute = hhmm
                        sched_target = self.security.schedule_mode
                        self.security.mode = sched_target
                    elif hhmm == self.security.schedule_disarm_time:
                        self._last_schedule_minute = hhmm
                        sched_target = "DISARMED"
                        self.security.mode = "DISARMED"

        if arm_target is not None:
            self._apply_preset_arms(arm_target)
        if sched_target is not None:
            if sched_target == "DISARMED":
                self.siren.stop()
            self._apply_preset_arms(sched_target)
        if fire_entry_reason is not None:
            self.siren.trigger(reason=fire_entry_reason)

    def _trigger_alarm_with_entry_delay(self, reason: str) -> None:
        with self._sec_lock:
            delay = self.security.entry_delay_seconds
            if delay > 0:
                if self._entry_deadline <= 0:
                    self._entry_deadline = time.monotonic() + float(delay)
                    self._entry_reason = reason
                return
        self.siren.trigger(reason=reason)

    def get_status(self) -> dict[str, Any]:
        """Return overall monitor status and per-zone snapshots for API/WebSocket consumers."""
        device_dict = None
        if self.device is not None:
            device_dict = {
                "index": self.device.index,
                "name": self.device.name,
                "hostapi": self.device.hostapi,
                "max_input_channels": self.device.max_input_channels,
                "default_samplerate": self.device.default_samplerate,
            }
        devices_list = [
            {
                "index": d.index,
                "name": d.name,
                "hostapi": d.hostapi,
                "max_input_channels": d.max_input_channels,
                "default_samplerate": d.default_samplerate,
            }
            for d in self.active_devices
        ]
        return {
            "running": self.running,
            "device": device_dict,
            "devices": devices_list,
            "samplerate": self.config.samplerate,
            "blocksize": self.config.blocksize,
            "overflows": self.input_overflows,
            "dropped_events": self.dropped_events,
            "dropped_analyses": self.dropped_analyses,
            "dropped_clips": self._writer.dropped_clips,
            "last_error": self.last_error,
            "recordings_dir": self.config.recordings_dir.name,
            "zones": self.get_zones_snapshot(),
            "siren": self.siren.snapshot(),
            "smart_filter": self.classifier.snapshot(),
            "security": self.get_security_snapshot(),
            "notifier": self.notifier.snapshot(mask_secrets=True),
        }

    def request_stop(self) -> None:
        """Signal the monitor loop to stop gracefully (safe from signal handlers)."""
        self._stop_event.set()

    def start_background(self) -> None:
        """Start monitoring in a background daemon thread (used by the web GUI)."""
        if self._bg_thread is not None and self._bg_thread.is_alive():
            return
        self._stop_event.clear()
        self.last_error = None
        self._bg_thread = threading.Thread(
            target=self._run_safe,
            name="audio-security-monitor",
            daemon=True,
        )
        self._bg_thread.start()

    def stop_background(self, timeout: float = 10.0) -> None:
        """Stop the background monitor thread and wait for clean shutdown."""
        self.request_stop()
        if self._bg_thread is not None:
            self._bg_thread.join(timeout=timeout)
            if not self._bg_thread.is_alive():
                self._bg_thread = None
            else:
                _logger.warning("Background monitor thread did not stop within %.1fs", timeout)

    def _run_safe(self) -> None:
        try:
            self.run()
        except Exception as exc:
            self.last_error = str(exc)
            self.running = False
            self.reporter.info(f"[ERROR] Audio monitor stopped with error: {exc}")

    def _on_clip_saved(self, saved: SavedClip) -> None:
        self.reporter.report_saved(saved)
        clip = saved.clip
        self.notifier.notify_clip(
            title=f"Saved Clip — {clip.zone_name}",
            message=f"{clip.duration_seconds:.1f}s clip | Peak {clip.peak_db:.1f} dBFS",
            wav_path=saved.path,
        )
        if self._on_saved_cb is not None:
            try:
                self._on_saved_cb(saved)
            except Exception:
                pass

    def _process_stream_block(
        self,
        stream_zones: list[ZoneMonitor],
        indata: np.ndarray,
        frames: int,
        status: sd.CallbackFlags,
    ) -> None:
        if status.input_overflow:
            self.input_overflows += 1

        self.total_frames += frames

        suppressed = self.siren.is_trigger_suppressed()
        use_ai = self.classifier.ai_ready

        for zm in stream_zones:
            ch = zm.config.channel_index
            if ch >= indata.shape[1]:
                if zm.config.slug not in self._channel_warned:
                    self._channel_warned.add(zm.config.slug)
                    _logger.warning(
                        "Zone %s requests channel %d, but stream only provides %d channel(s)",
                        zm.config.slug,
                        ch,
                        indata.shape[1],
                    )
                continue
            ch_block = indata[:, ch]
            self._fanout_listen(zm.config.slug, ch_block, zm.samplerate)
            events, completed_clip = zm.process_block(
                ch_block,
                suppress_triggers=suppressed,
                require_classification=use_ai,
            )
            for event in events:
                self._enqueue_event(event)
            req = zm.pop_pending_analysis()
            if req is not None:
                self._enqueue_analysis(zm, req)
            if completed_clip is not None:
                self._writer.enqueue(completed_clip)

    def _audio_callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info,
        status: sd.CallbackFlags,
    ) -> None:
        with self._zones_lock:
            zones_copy = list(self.zones)
        self._process_stream_block(zones_copy, indata, frames, status)

    def _inference_worker(self) -> None:
        """Dedicated worker thread running ONNX classification off monitor & asyncio loops."""
        while True:
            req = self._analysis_queue.get()
            try:
                try:
                    zm = self._find_zone(req.zone_slug)
                except KeyError:
                    continue
                result = self.classifier.classify(req.samples, req.samplerate)
                if result.allow:
                    event = zm.confirm_threat(
                        req.token,
                        label=result.label,
                        category=result.category,
                        confidence=result.confidence,
                        top_classes=result.top_classes,
                        event_id=result.event_id,
                    )
                else:
                    event = zm.reject_as_noise(
                        req.token,
                        label=result.label,
                        category=result.category,
                        confidence=result.confidence,
                        top_classes=result.top_classes,
                        event_id=result.event_id,
                        discard_clip=self.classifier.discard_ignored_clips,
                    )
                if event is not None:
                    self._enqueue_event(event)
                    if not self.running:
                        self._drain_events()
            except Exception as exc:
                _logger.warning("Inference worker error: %s", exc)
            finally:
                self._analysis_queue.task_done()

    def _timer_worker(self) -> None:
        """Dedicated timer thread ensuring entry/exit delays and schedules fire reliably."""
        while True:
            time.sleep(0.25)
            try:
                self._tick_security_timers()
            except Exception as exc:
                _logger.warning("Security timer worker error: %s", exc)

    def _drain_analyses(self) -> None:
        # Classification now executes asynchronously on _inference_thread.
        return

    def _drain_events(self, *, trigger_siren: bool = True) -> None:
        while True:
            try:
                event = self._event_queue.get_nowait()
            except queue.Empty:
                break
            self.reporter.report_event(event)
            if trigger_siren and event.kind == "ALERT":
                self._trigger_alarm_with_entry_delay(event.zone_slug)
                cls_info = (
                    f" ({event.classification_label} {event.classification_confidence * 100:.0f}%)"
                    if event.classification_label and event.classification_confidence is not None
                    else f" ({event.classification_label})"
                    if event.classification_label
                    else ""
                )
                self.notifier.notify_alert(
                    title=f"Security Alert — {event.zone_name}{cls_info}",
                    message=f"RMS {event.rms_db:.1f} dBFS | Peak {event.peak_db:.1f} dBFS (threshold {event.threshold_db:.1f} dBFS)",
                )
            if self._on_event_cb is not None:
                try:
                    self._on_event_cb(event)
                except Exception:
                    pass

    def _resolve_device_groups(self) -> list[tuple[DeviceSelection, int, int, list[ZoneMonitor]]]:
        """Group configured local PortAudio zones by resolved device and align sample rates."""
        with self._zones_lock:
            zones_copy = [zm for zm in self.zones if zm.config.source_type == "local"]

        if not zones_copy:
            return []

        # Determine minimum required channels for each distinct selector before resolving
        selector_min_ch: dict[Optional[str | int], int] = {}
        for zm in zones_copy:
            sel = zm.config.device if zm.config.device is not None else self.config.device
            needed = zm.config.channel_index + 1
            if sel not in selector_min_ch or needed > selector_min_ch[sel]:
                selector_min_ch[sel] = needed

        resolved_by_selector: dict[Optional[str | int], DeviceSelection] = {}
        for sel, min_ch in selector_min_ch.items():
            resolved_by_selector[sel] = resolve_input_device(selector=sel, min_channels=min_ch)

        grouped: dict[int, tuple[DeviceSelection, list[ZoneMonitor]]] = {}
        for zm in zones_copy:
            sel = zm.config.device if zm.config.device is not None else self.config.device
            dev = resolved_by_selector[sel]
            if dev.index not in grouped:
                grouped[dev.index] = (dev, [])
            grouped[dev.index][1].append(zm)

        plans: list[tuple[DeviceSelection, int, int, list[ZoneMonitor]]] = []
        for dev, group_zones in grouped.values():
            channels = max(zm.config.channel_index for zm in group_zones) + 1
            samplerate = self.config.samplerate
            try:
                sd.check_input_settings(
                    device=dev.index,
                    channels=channels,
                    samplerate=samplerate,
                    dtype="float32",
                )
            except Exception:
                if dev.default_samplerate > 0 and dev.default_samplerate != samplerate:
                    samplerate = dev.default_samplerate

            # Rebuild any zone whose buffer sample rate doesn't match this device's actual rate
            aligned_zones: list[ZoneMonitor] = []
            with self._zones_lock:
                by_slug = {item.config.slug: i for i, item in enumerate(self.zones)}
                for zm in group_zones:
                    pos = by_slug.get(zm.config.slug)
                    if pos is None:
                        continue
                    if zm.samplerate != samplerate:
                        replacement = self._build_zone_monitor(zm.config, samplerate=samplerate)
                        replacement.set_device_info(dev.index, dev.name)
                        self.zones[pos] = replacement
                        aligned_zones.append(replacement)
                    else:
                        zm.set_device_info(dev.index, dev.name)
                        aligned_zones.append(zm)

            plans.append((dev, channels, samplerate, aligned_zones))

        return plans

    def run(self) -> None:
        """Open all required input streams and monitor until stopped or duration expires."""
        with _windows_com_scope():
            self._run_loop()

    def _run_loop(self) -> None:
        self._stop_event.clear()
        self.last_error = None

        plans = self._resolve_device_groups()
        if not plans:
            self.active_devices = []
            self.device = None
            return

        self.active_devices = [dev for dev, _ch, _sr, _zms in plans]
        self.device = self.active_devices[0]
        if len(plans) == 1:
            self.config.samplerate = plans[0][2]

        self._writer.start()

        sf_snap = self.classifier.snapshot()
        sf_desc = (
            f"ON (YAMNet={'ready' if sf_snap['model_loaded'] else 'unavailable'}, "
            f"HPF={sf_snap['highpass_hz']:.0f}Hz {'on' if sf_snap['highpass_enabled'] else 'off'}, "
            f"SNR=+{sf_snap['min_snr_db']:.0f}dB {'on' if sf_snap['adaptive_floor_enabled'] else 'off'})"
            if sf_snap["enabled"]
            else "OFF (threshold only)"
        )
        device_lines = "\n".join(
            f"  Device       : [{dev.index}] {dev.name} ({dev.hostapi}) | {sr} Hz | {ch} ch"
            for dev, ch, sr, _zms in plans
        )
        with self._zones_lock:
            zones_copy = list(self.zones)
        zone_summary = ", ".join(
            f"{zm.config.name}=In{zm.config.channel_index + 1} [{zm.sensor_mode}]"
            f" (thresh {zm.config.threshold_db:.1f} dBFS)"
            for zm in zones_copy
        )
        self.reporter.info(
            f"Starting audio security monitor\n"
            f"{device_lines}\n"
            f"  Smart Filter : {sf_desc}\n"
            f"  Zones ({len(zones_copy)})   : {zone_summary}\n"
            f"  Recordings   : {self.config.recordings_dir.resolve()}"
        )

        start_monotonic = time.monotonic()
        last_meter = 0.0

        try:
            with contextlib.ExitStack() as stack:
                for dev, channels, samplerate, group_zones in plans:
                    def _make_cb(target_zones: list[ZoneMonitor]):
                        def _cb(indata, frames, time_info, status):
                            self._process_stream_block(target_zones, indata, frames, status)
                        return _cb

                    stack.enter_context(
                        sd.InputStream(
                            device=dev.index,
                            channels=channels,
                            samplerate=samplerate,
                            blocksize=self.config.blocksize,
                            dtype="float32",
                            callback=_make_cb(group_zones),
                        )
                    )

                self.running = True
                while not self._stop_event.is_set():
                    self._tick_security_timers()
                    self._drain_analyses()
                    self._drain_events()
                    now_mono = time.monotonic()
                    if self.config.duration is not None and (now_mono - start_monotonic) >= self.config.duration:
                        break
                    if (now_mono - last_meter) >= self.config.meter_interval:
                        with self._zones_lock:
                            self.reporter.render_meter(list(self.zones))
                        last_meter = now_mono
                    self._stop_event.wait(timeout=0.05)
        finally:
            self.running = False
            self.siren.stop()
            with self._zones_lock:
                zones_copy = list(self.zones)
            for zm in zones_copy:
                partial = zm.flush()
                if partial is not None:
                    self._writer.enqueue(partial)
            self._drain_events(trigger_siren=False)
            self._writer.stop()
            self.reporter.finish()
            elapsed = time.monotonic() - start_monotonic
            self.reporter.info(
                f"Monitor stopped after {elapsed:.1f}s | "
                f"clips saved={len(self._writer.saved_clips)} | "
                f"overflows={self.input_overflows}"
            )
