"""PortAudio device discovery tailored for Focusrite Scarlett 2i4 on Linux and Windows."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Optional

import sounddevice as sd

_SCARLETT_KEYWORDS = ("scarlett", "focusrite")


def _is_scarlett_device(dev: DeviceSelection) -> bool:
    name = dev.name.lower()
    return any(kw in name for kw in _SCARLETT_KEYWORDS)


@dataclass(frozen=True)
class DeviceSelection:
    """Resolved PortAudio input device metadata."""

    index: int
    name: str
    hostapi: str
    max_input_channels: int
    default_samplerate: int


def list_input_devices() -> list[DeviceSelection]:
    """Return all PortAudio devices that expose at least one input channel."""
    hostapis = list(sd.query_hostapis())
    devices = list(sd.query_devices())
    result: list[DeviceSelection] = []
    for idx, dev in enumerate(devices):
        if dev["max_input_channels"] > 0:
            api_name = hostapis[dev["hostapi"]]["name"]
            result.append(
                DeviceSelection(
                    index=idx,
                    name=str(dev["name"]),
                    hostapi=str(api_name),
                    max_input_channels=int(dev["max_input_channels"]),
                    default_samplerate=int(dev["default_samplerate"]),
                )
            )
    return result


def resolve_input_device(
    selector: Optional[str | int] = None,
    min_channels: int = 2,
) -> DeviceSelection:
    """Resolve a PortAudio input device by explicit index, substring, or Scarlett auto-detection.

    When selector is None, prefers PipeWire/JACK 'Scarlett 2i4 Pro' (shares cleanly with
    PipeWire without exclusive ALSA locking), then ALSA 'Scarlett 2i4 USB', then any
    other 'Scarlett' device, then PipeWire/default input.
    """
    candidates = list_input_devices()
    if not candidates:
        raise RuntimeError("No PortAudio input devices found.")

    if selector is not None:
        # Allow numeric string CLI args like "--device 12"
        if isinstance(selector, str) and selector.isdigit():
            selector = int(selector)

        if isinstance(selector, int):
            for dev in candidates:
                if dev.index == selector:
                    if dev.max_input_channels < min_channels:
                        raise ValueError(
                            f"Device [{dev.index}] '{dev.name}' only has "
                            f"{dev.max_input_channels} input channel(s); need {min_channels}."
                        )
                    return dev
            raise ValueError(f"PortAudio input device index {selector} not found.")

        needle = str(selector).lower()
        matches = [
            dev
            for dev in candidates
            if needle in dev.name.lower() and dev.max_input_channels >= min_channels
        ]
        if not matches:
            available = ", ".join(f"[{d.index}] {d.name} ({d.hostapi})" for d in candidates)
            raise ValueError(
                f"No input device matching '{selector}' with >= {min_channels} channels. "
                f"Available: {available}"
            )
        return matches[0]

    eligible = [d for d in candidates if d.max_input_channels >= min_channels]
    if not eligible:
        raise RuntimeError(f"No input device found with >= {min_channels} channels.")

    if sys.platform == "win32":
        # Priority order for Scarlett 2i4 on Windows:
        # 1. Focusrite/Scarlett via WASAPI (low-latency shared mode, coexists with desktop audio)
        for api_hint in ("wasapi", "directsound", "mme", "wdm-ks"):
            for dev in eligible:
                if _is_scarlett_device(dev) and api_hint in dev.hostapi.lower():
                    return dev
        # 2. Any remaining Focusrite/Scarlett device
        for dev in eligible:
            if _is_scarlett_device(dev):
                return dev
    else:
        # Priority order for Scarlett 2i4 under Linux PipeWire/ALSA:
        # 1. Scarlett via JACK/PipeWire (non-exclusive, coexists with desktop PipeWire)
        for dev in eligible:
            if _is_scarlett_device(dev) and "jack" in dev.hostapi.lower():
                return dev
        # 2. Scarlett via ALSA or any other host API
        for dev in eligible:
            if _is_scarlett_device(dev):
                return dev
        # 3. Fallback to PipeWire / default input
        for name in ("pipewire", "default"):
            for dev in eligible:
                if dev.name.lower() == name:
                    return dev

    # Fallback to PortAudio's default input device if it meets channel requirements
    try:
        default_in = sd.default.device[0]
        if isinstance(default_in, int) and default_in >= 0:
            for dev in eligible:
                if dev.index == default_in:
                    return dev
    except Exception:
        pass

    return eligible[0]
