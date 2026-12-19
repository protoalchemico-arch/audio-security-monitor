"""Configuration models for the dual-zone audio security monitor."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .siren import SirenConfig


@dataclass
class SmartFilterConfig:
    """Configuration for hybrid DSP + offline AI sound classification filtering."""

    enabled: bool = True
    highpass_enabled: bool = True
    highpass_hz: float = 200.0
    adaptive_floor_enabled: bool = True
    min_snr_db: float = 10.0
    min_confidence: float = 0.25
    analysis_window_seconds: float = 0.85
    ignore_cooldown_seconds: float = 1.5
    discard_ignored_clips: bool = True
    allow_glass_break: bool = True
    allow_voices: bool = True
    allow_doors_footsteps: bool = True
    allow_unclassified: bool = True
    custom_ignore_threshold: float = 0.82

    def __post_init__(self) -> None:
        self.highpass_hz = max(0.0, min(1000.0, float(self.highpass_hz)))
        self.min_snr_db = max(0.0, min(40.0, float(self.min_snr_db)))
        self.min_confidence = max(0.05, min(0.95, float(self.min_confidence)))
        self.analysis_window_seconds = max(0.3, min(3.0, float(self.analysis_window_seconds)))
        self.ignore_cooldown_seconds = max(0.0, min(15.0, float(self.ignore_cooldown_seconds)))
        self.custom_ignore_threshold = max(0.5, min(0.98, float(self.custom_ignore_threshold)))

    def to_dict(self) -> dict[str, object]:
        return {
            "enabled": bool(self.enabled),
            "highpass_enabled": bool(self.highpass_enabled),
            "highpass_hz": round(self.highpass_hz, 1),
            "adaptive_floor_enabled": bool(self.adaptive_floor_enabled),
            "min_snr_db": round(self.min_snr_db, 1),
            "min_confidence": round(self.min_confidence, 2),
            "analysis_window_seconds": round(self.analysis_window_seconds, 2),
            "ignore_cooldown_seconds": round(self.ignore_cooldown_seconds, 1),
            "discard_ignored_clips": bool(self.discard_ignored_clips),
            "allow_glass_break": bool(self.allow_glass_break),
            "allow_voices": bool(self.allow_voices),
            "allow_doors_footsteps": bool(self.allow_doors_footsteps),
            "allow_unclassified": bool(self.allow_unclassified),
            "custom_ignore_threshold": round(self.custom_ignore_threshold, 2),
        }


VALID_SENSOR_MODES: tuple[str, ...] = ("microphone", "contact", "contact_tamper")
MAX_CHANNEL_INDEX: int = 63
MAX_PRE_TRIGGER_SECONDS: float = 30.0
MAX_POST_TRIGGER_SECONDS: float = 120.0
MAX_CLIP_SECONDS_LIMIT: float = 600.0
MIN_THRESHOLD_DB: float = -120.0
MAX_THRESHOLD_DB: float = 0.0


@dataclass
class ZoneConfig:
    """Configuration for a single independent audio monitoring zone."""

    name: str
    slug: str
    channel_index: int
    device: Optional[str | int] = None
    source_type: str = "local"  # "local" (PortAudio) or "remote" (Phone/WebSocket)
    threshold_db: float = -35.0
    armed: bool = True
    sensor_mode: str = "microphone"
    pre_trigger_seconds: float = 3.0
    post_trigger_seconds: float = 5.0
    max_clip_seconds: float = 60.0

    def __post_init__(self) -> None:
        self.name = str(self.name or "Zone").strip()[:64] or "Zone"
        self.slug = str(self.slug or "zone").strip()[:64] or "zone"
        if self.channel_index < 0 or self.channel_index > MAX_CHANNEL_INDEX:
            raise ValueError(
                f"channel_index must be in [0, {MAX_CHANNEL_INDEX}], got {self.channel_index}"
            )
        self.threshold_db = max(MIN_THRESHOLD_DB, min(MAX_THRESHOLD_DB, float(self.threshold_db)))
        if self.sensor_mode not in VALID_SENSOR_MODES:
            raise ValueError(
                f"sensor_mode must be one of {VALID_SENSOR_MODES}, got {self.sensor_mode!r}"
            )
        if self.pre_trigger_seconds < 0 or self.pre_trigger_seconds > MAX_PRE_TRIGGER_SECONDS:
            raise ValueError(f"pre_trigger_seconds must be in [0, {MAX_PRE_TRIGGER_SECONDS}]")
        if self.post_trigger_seconds <= 0 or self.post_trigger_seconds > MAX_POST_TRIGGER_SECONDS:
            raise ValueError(f"post_trigger_seconds must be in (0, {MAX_POST_TRIGGER_SECONDS}]")
        if self.max_clip_seconds <= 0 or self.max_clip_seconds > MAX_CLIP_SECONDS_LIMIT:
            raise ValueError(f"max_clip_seconds must be in (0, {MAX_CLIP_SECONDS_LIMIT}]")


@dataclass
class MonitorConfig:
    """Top-level runtime configuration for the audio security monitor."""

    device: Optional[str | int] = None
    samplerate: int = 48000
    blocksize: int = 1024
    recordings_dir: Path = field(default_factory=lambda: Path("recordings"))
    meter_interval: float = 0.2
    show_meter: bool = True
    duration: Optional[float] = None
    zones: tuple[ZoneConfig, ...] = field(
        default_factory=lambda: (
            ZoneConfig(name="Zone 1", slug="zone1", channel_index=0, threshold_db=-35.0),
            ZoneConfig(name="Zone 2", slug="zone2", channel_index=1, threshold_db=-35.0),
        )
    )
    siren: SirenConfig = field(default_factory=SirenConfig)
    smart_filter: SmartFilterConfig = field(default_factory=SmartFilterConfig)

    @property
    def required_channels(self) -> int:
        if not self.zones:
            raise ValueError("At least one zone must be configured.")
        return max(z.channel_index for z in self.zones) + 1
