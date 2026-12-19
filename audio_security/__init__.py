"""Offline AI-powered multi-zone audio security monitor."""

from .config import MonitorConfig, ZoneConfig
from .dsp import calculate_peak_dbfs, calculate_rms_dbfs, float32_to_pcm16
from .engine import AudioSecurityMonitor
from .siren import SirenConfig, SirenController, synthesize_siren_waveform

__all__ = [
    "AudioSecurityMonitor",
    "MonitorConfig",
    "ZoneConfig",
    "SirenConfig",
    "SirenController",
    "calculate_peak_dbfs",
    "calculate_rms_dbfs",
    "float32_to_pcm16",
    "synthesize_siren_waveform",
]
