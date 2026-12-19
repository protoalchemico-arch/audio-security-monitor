"""Digital signal processing helpers for real-time audio level measurement and filtering."""

from __future__ import annotations

from math import gcd

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt, sosfilt_zi

MIN_AMPLITUDE = 1e-12  # -240 dBFS floor to avoid log10(0)


def calculate_rms_dbfs(samples: np.ndarray) -> float:
    """Return RMS level in dBFS for a 1D float audio array normalized to [-1, 1]."""
    if samples.size == 0:
        return -240.0
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
    return float(20.0 * np.log10(max(rms, MIN_AMPLITUDE)))


def calculate_peak_dbfs(samples: np.ndarray) -> float:
    """Return peak level in dBFS for a 1D float audio array normalized to [-1, 1]."""
    if samples.size == 0:
        return -240.0
    peak = float(np.max(np.abs(samples)))
    return float(20.0 * np.log10(max(peak, MIN_AMPLITUDE)))


def float32_to_pcm16(samples: np.ndarray) -> bytes:
    """Clip float32 audio in [-1.0, 1.0] and convert to little-endian 16-bit PCM bytes."""
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = np.rint(clipped * 32767.0).astype("<i2")
    return pcm.tobytes()


class HighPassFilter:
    """Stateful 2nd-order Butterworth high-pass filter for suppressing low-frequency rumble.

    Cuts sub-bass street traffic, trucks, wind, and HVAC hum before RMS trigger detection
    while leaving the recorded/classified audio stream unmodified.
    """

    def __init__(self, samplerate: int, cutoff_hz: float = 200.0, enabled: bool = True) -> None:
        self.samplerate = int(samplerate)
        self.enabled = bool(enabled)
        self.cutoff_hz: float = 0.0
        self._sos: np.ndarray | None = None
        self._zi: np.ndarray | None = None
        self.configure(cutoff_hz=cutoff_hz, enabled=enabled)

    def configure(self, *, cutoff_hz: float | None = None, enabled: bool | None = None) -> None:
        if enabled is not None:
            self.enabled = bool(enabled)
        if cutoff_hz is not None:
            nyquist = 0.5 * float(self.samplerate)
            clamped = max(0.0, min(nyquist * 0.8, float(cutoff_hz)))
            if clamped != self.cutoff_hz or self._sos is None:
                self.cutoff_hz = clamped
                if self.cutoff_hz >= 10.0:
                    self._sos = butter(
                        2,
                        self.cutoff_hz,
                        btype="highpass",
                        fs=self.samplerate,
                        output="sos",
                    )
                    self._zi = sosfilt_zi(self._sos) * 0.0
                else:
                    self._sos = None
                    self._zi = None

    def reset(self) -> None:
        if self._sos is not None:
            self._zi = sosfilt_zi(self._sos) * 0.0

    def process(self, samples: np.ndarray) -> np.ndarray:
        """Filter a 1D float32 audio block, returning the filtered float32 block."""
        if not self.enabled or self._sos is None or self._zi is None or samples.size == 0:
            return samples
        filtered, self._zi = sosfilt(self._sos, samples.astype(np.float64), zi=self._zi)
        return filtered.astype(np.float32)


def resample_to_16k(samples: np.ndarray, orig_samplerate: int) -> np.ndarray:
    """Resample a 1D float32 mono waveform to 16,000 Hz for YAMNet inference."""
    target_sr = 16000
    mono = np.asarray(samples, dtype=np.float32).reshape(-1)
    if mono.size == 0 or orig_samplerate == target_sr:
        return mono
    g = gcd(int(orig_samplerate), target_sr)
    up = target_sr // g
    down = int(orig_samplerate) // g
    resampled = resample_poly(mono.astype(np.float64), up=up, down=down)
    return np.clip(resampled, -1.0, 1.0).astype(np.float32)
