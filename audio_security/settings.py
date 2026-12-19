"""Persistent JSON settings store for zones, siren, smart filter, security presets, and notifications."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import re
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from .config import VALID_SENSOR_MODES, MonitorConfig, SmartFilterConfig, ZoneConfig
from .siren import SirenConfig

DEFAULT_SETTINGS_PATH = Path("settings.json")
PIN_MIN_LENGTH = 4
PIN_MAX_LENGTH = 32
_PBKDF2_ITERATIONS = 200_000
_HHMM_RE = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")
_logger = logging.getLogger(__name__)


def validate_hhmm(value: str, field_name: str = "time") -> str:
    cleaned = str(value).strip()
    if not _HHMM_RE.match(cleaned):
        raise ValueError(f"{field_name} must be in HH:MM 24-hour format (00:00-23:59), got {value!r}")
    return cleaned


def validate_pin_format(pin: str) -> str:
    if not isinstance(pin, str):
        raise ValueError("PIN must be a string.")
    cleaned = pin.strip()
    if len(cleaned) < PIN_MIN_LENGTH:
        raise ValueError(f"PIN must be at least {PIN_MIN_LENGTH} characters long and cannot be empty.")
    if len(cleaned) > PIN_MAX_LENGTH:
        raise ValueError(f"PIN must be at most {PIN_MAX_LENGTH} characters long.")
    return cleaned


def is_hashed_pin(value: str) -> bool:
    return isinstance(value, str) and value.startswith("pbkdf2_sha256$")


def hash_pin(raw_pin: str) -> str:
    validated = validate_pin_format(raw_pin)
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", validated.encode("utf-8"), salt, _PBKDF2_ITERATIONS)
    return f"pbkdf2_sha256${_PBKDF2_ITERATIONS}${salt.hex()}${digest.hex()}"


def verify_pin(candidate: str, stored_hash: str) -> bool:
    if not candidate or not stored_hash:
        return False
    if not is_hashed_pin(stored_hash):
        return False
    try:
        _alg, iter_str, salt_hex, digest_hex = stored_hash.split("$", 3)
        iterations = int(iter_str)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(digest_hex)
    except Exception:
        return False
    actual = hashlib.pbkdf2_hmac("sha256", candidate.strip().encode("utf-8"), salt, iterations)
    return hmac.compare_digest(actual, expected)


@dataclass
class SecurityModeConfig:
    """Security arming preset, entry/exit countdown delays, and optional daily schedule."""

    mode: str = "AWAY"  # "AWAY", "NIGHT", "DISARMED", "CUSTOM"
    exit_delay_seconds: int = 0
    entry_delay_seconds: int = 0
    pin_code: str = ""
    pin_hash: str = ""
    schedule_enabled: bool = False
    schedule_arm_time: str = "23:00"
    schedule_disarm_time: str = "07:00"
    schedule_mode: str = "NIGHT"

    def __post_init__(self) -> None:
        if self.mode not in ("AWAY", "NIGHT", "DISARMED", "CUSTOM"):
            self.mode = "AWAY"
        self.exit_delay_seconds = max(0, min(120, int(self.exit_delay_seconds)))
        self.entry_delay_seconds = max(0, min(120, int(self.entry_delay_seconds)))
        # Migrate plaintext pin_code into salted PBKDF2 pin_hash and clear plaintext
        raw = str(self.pin_code or "").strip()
        if raw and not self.pin_hash:
            self.pin_hash = raw if is_hashed_pin(raw) else hash_pin(raw)
        self.pin_code = ""
        if self.pin_hash and not is_hashed_pin(self.pin_hash):
            self.pin_hash = hash_pin(self.pin_hash)
        self.schedule_arm_time = validate_hhmm(self.schedule_arm_time, "schedule_arm_time")
        self.schedule_disarm_time = validate_hhmm(self.schedule_disarm_time, "schedule_disarm_time")
        if self.schedule_mode not in ("AWAY", "NIGHT"):
            self.schedule_mode = "NIGHT"

    def has_pin(self) -> bool:
        return bool(self.pin_hash)

    def check_pin(self, candidate: str) -> bool:
        return verify_pin(candidate, self.pin_hash)

    def set_pin(self, new_pin: str) -> None:
        self.pin_hash = hash_pin(new_pin)
        self.pin_code = ""

    def to_dict(self, *, include_pin: bool = False) -> dict[str, Any]:
        data: dict[str, Any] = {
            "mode": self.mode,
            "exit_delay_seconds": self.exit_delay_seconds,
            "entry_delay_seconds": self.entry_delay_seconds,
            "pin_enabled": self.has_pin(),
            "schedule_enabled": bool(self.schedule_enabled),
            "schedule_arm_time": self.schedule_arm_time,
            "schedule_disarm_time": self.schedule_disarm_time,
            "schedule_mode": self.schedule_mode,
        }
        if include_pin:
            data["pin_hash"] = self.pin_hash
        return data

    def to_storage_dict(self) -> dict[str, Any]:
        return self.to_dict(include_pin=True)


@dataclass
class NotifierConfig:
    """Configuration for instant push notifications via ntfy, Telegram, or Discord."""

    enabled: bool = False
    ntfy_url: str = ""
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    discord_webhook_url: str = ""
    attach_wav: bool = False

    def to_dict(self, *, mask_secrets: bool = True) -> dict[str, Any]:
        def _mask(val: str) -> str:
            if not val or not mask_secrets:
                return val
            if len(val) <= 10:
                return "••••••"
            return val[:4] + "••••" + val[-4:]

        return {
            "enabled": bool(self.enabled),
            "ntfy_url": self.ntfy_url,
            "telegram_bot_token": _mask(self.telegram_bot_token),
            "telegram_chat_id": self.telegram_chat_id,
            "discord_webhook_url": _mask(self.discord_webhook_url),
            "has_telegram": bool(self.telegram_bot_token and self.telegram_chat_id),
            "has_discord": bool(self.discord_webhook_url),
            "has_ntfy": bool(self.ntfy_url),
            "attach_wav": bool(self.attach_wav),
        }

    def to_storage_dict(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "ntfy_url": self.ntfy_url,
            "telegram_bot_token": self.telegram_bot_token,
            "telegram_chat_id": self.telegram_chat_id,
            "discord_webhook_url": self.discord_webhook_url,
            "attach_wav": bool(self.attach_wav),
        }


def save_settings(
    path: Path,
    *,
    zones: list[dict[str, Any]],
    siren: dict[str, Any],
    smart_filter: dict[str, Any],
    security: dict[str, Any],
    notifier: dict[str, Any],
) -> None:
    """Persist runtime configuration atomically to disk."""
    local_zones = [
        {
            "name": z["name"],
            "slug": z["slug"],
            "channel_index": int(z["channel_index"]),
            "device": z.get("device"),
            "threshold_db": float(z["threshold_db"]),
            "armed": bool(z["armed"]),
            "sensor_mode": z.get("sensor_mode", "microphone"),
        }
        for z in zones
        if z.get("source_type", "local") == "local"
    ]
    payload = {
        "version": 1,
        "zones": local_zones,
        "siren": {
            "enabled": bool(siren.get("enabled", True)),
            "duration_seconds": float(siren.get("duration_seconds", 5.0)),
            "volume": float(siren.get("volume", 0.8)),
            "cooldown_seconds": float(siren.get("cooldown_seconds", 2.0)),
            "deterrence_mode": str(siren.get("deterrence_mode", "siren")),
            "custom_wav_path": siren.get("custom_wav_path") or "",
        },
        "smart_filter": {
            k: smart_filter[k]
            for k in (
                "enabled",
                "highpass_enabled",
                "highpass_hz",
                "adaptive_floor_enabled",
                "min_snr_db",
                "min_confidence",
                "discard_ignored_clips",
                "allow_glass_break",
                "allow_voices",
                "allow_doors_footsteps",
                "allow_unclassified",
                "custom_ignore_threshold",
            )
            if k in smart_filter
        },
        "security": security,
        "notifier": notifier,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    tmp.replace(path)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def load_settings(path: Path) -> Optional[dict[str, Any]]:
    """Load persisted settings JSON if present. Raises ValueError on corrupted JSON."""
    path = Path(path)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        _logger.error("Corrupted settings file %s: %s", path, exc)
        raise ValueError(f"Failed to parse settings file {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Settings file {path} must contain a JSON object.")
    return data


def apply_saved_settings(
    config: MonitorConfig,
    saved: dict[str, Any],
) -> tuple[SecurityModeConfig, NotifierConfig]:
    """Hydrate MonitorConfig in-place from saved settings and return SecurityModeConfig & NotifierConfig."""
    raw_zones = saved.get("zones")
    if isinstance(raw_zones, list) and raw_zones:
        loaded_zones: list[ZoneConfig] = []
        for idx, z in enumerate(raw_zones):
            if not isinstance(z, dict):
                continue
            mode = str(z.get("sensor_mode", "microphone"))
            if mode not in VALID_SENSOR_MODES:
                mode = "microphone"
            raw_slug = str(z.get("slug") or f"zone{idx + 1}")
            clean_slug = re.sub(r"[^a-z0-9]+", "_", raw_slug.strip().lower()).strip("_") or f"zone{idx + 1}"
            raw_ch = max(0, min(63, int(z.get("channel_index", idx))))
            loaded_zones.append(
                ZoneConfig(
                    name=str(z.get("name") or f"Zone {idx + 1}")[:64],
                    slug=clean_slug[:64],
                    channel_index=raw_ch,
                    device=z.get("device"),
                    threshold_db=float(z.get("threshold_db", -35.0)),
                    armed=bool(z.get("armed", True)),
                    sensor_mode=mode,
                )
            )
        if loaded_zones:
            config.zones = tuple(loaded_zones)

    raw_siren = saved.get("siren")
    if isinstance(raw_siren, dict):
        config.siren = SirenConfig(
            enabled=bool(raw_siren.get("enabled", config.siren.enabled)),
            duration_seconds=float(raw_siren.get("duration_seconds", config.siren.duration_seconds)),
            volume=float(raw_siren.get("volume", config.siren.volume)),
            cooldown_seconds=float(raw_siren.get("cooldown_seconds", config.siren.cooldown_seconds)),
            samplerate=config.samplerate,
            deterrence_mode=str(raw_siren.get("deterrence_mode", "siren")),
            custom_wav_path=str(raw_siren.get("custom_wav_path") or ""),
        )

    raw_sf = saved.get("smart_filter")
    if isinstance(raw_sf, dict):
        sf_kwargs = {
            k: v for k, v in raw_sf.items() if hasattr(SmartFilterConfig, k)
        }
        config.smart_filter = SmartFilterConfig(**sf_kwargs)

    raw_sec = saved.get("security")
    security_cfg = SecurityModeConfig()
    if isinstance(raw_sec, dict):
        security_cfg = SecurityModeConfig(
            mode=str(raw_sec.get("mode", "AWAY")),
            exit_delay_seconds=int(raw_sec.get("exit_delay_seconds", 0)),
            entry_delay_seconds=int(raw_sec.get("entry_delay_seconds", 0)),
            pin_code=str(raw_sec.get("pin_code", "")),
            pin_hash=str(raw_sec.get("pin_hash", "")),
            schedule_enabled=bool(raw_sec.get("schedule_enabled", False)),
            schedule_arm_time=str(raw_sec.get("schedule_arm_time", "23:00")),
            schedule_disarm_time=str(raw_sec.get("schedule_disarm_time", "07:00")),
            schedule_mode=str(raw_sec.get("schedule_mode", "NIGHT")),
        )

    raw_not = saved.get("notifier")
    notifier_cfg = NotifierConfig()
    if isinstance(raw_not, dict):
        notifier_cfg = NotifierConfig(
            enabled=bool(raw_not.get("enabled", False)),
            ntfy_url=str(raw_not.get("ntfy_url", "")),
            telegram_bot_token=str(raw_not.get("telegram_bot_token", "")),
            telegram_chat_id=str(raw_not.get("telegram_chat_id", "")),
            discord_webhook_url=str(raw_not.get("discord_webhook_url", "")),
            attach_wav=bool(raw_not.get("attach_wav", False)),
        )

    return security_cfg, notifier_cfg
