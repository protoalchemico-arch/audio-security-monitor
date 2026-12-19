"""Synthesized audible security siren with asynchronous playback and feedback suppression."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from .dsp import float32_to_pcm16


VALID_DETERRENCE_MODES: tuple[str, ...] = ("siren", "warning_chime", "escalate", "custom_wav")


@dataclass
class SirenConfig:
    """Configuration for the synthesized audible alarm siren and deterrence modes."""

    enabled: bool = True
    duration_seconds: float = 5.0
    volume: float = 0.8
    cooldown_seconds: float = 2.0
    samplerate: int = 48000
    deterrence_mode: str = "siren"  # "siren", "warning_chime", "escalate", "custom_wav"
    custom_wav_path: str = ""

    def __post_init__(self) -> None:
        self.duration_seconds = max(0.5, min(60.0, float(self.duration_seconds)))
        self.volume = max(0.0, min(1.0, float(self.volume)))
        self.cooldown_seconds = max(0.0, float(self.cooldown_seconds))
        if self.samplerate <= 0:
            raise ValueError("samplerate must be > 0")
        if self.deterrence_mode not in VALID_DETERRENCE_MODES:
            self.deterrence_mode = "siren"
        self.custom_wav_path = str(self.custom_wav_path or "")


def synthesize_siren_waveform(
    duration_seconds: float = 5.0,
    samplerate: int = 48000,
    volume: float = 0.8,
    channels: int = 2,
) -> np.ndarray:
    """Synthesize a loud, unmistakable dual-tone sweeping security siren in float32 [-1, 1].

    Combines a rapid alternating hi-lo two-tone alarm with continuous pitch sweeps and
    rich odd/even harmonics so it is immediately distinguishable from ambient speech/music.
    """
    duration = max(0.1, float(duration_seconds))
    vol = max(0.0, min(1.0, float(volume)))
    n_samples = max(1, int(round(duration * samplerate)))
    t = np.arange(n_samples, dtype=np.float64) / float(samplerate)

    # Alternating two-tone + urgent sweep modulation (780 Hz <-> 1580 Hz at 2.2 cycles/sec)
    sweep_hz = 2.2
    lfo = np.sin(2.0 * np.pi * sweep_hz * t)
    # Sharpen the sine slightly with tanh so it lingers on high & low tones like an electronic siren
    shaped = np.tanh(1.8 * lfo) / np.tanh(1.8)
    inst_freq = 1180.0 + 400.0 * shaped  # 780 Hz to 1580 Hz

    phase = 2.0 * np.pi * np.cumsum(inst_freq) / float(samplerate)

    # Fundamental + cutting harmonics for unmistakable alarm presence
    signal = (
        0.74 * np.sin(phase)
        + 0.22 * np.sin(2.0 * phase)
        + 0.14 * np.sin(3.0 * phase)
    )

    # Normalize peak to 0.95 then apply user volume
    peak = float(np.max(np.abs(signal)))
    if peak > 0.0:
        signal = (signal / peak) * 0.95 * vol

    # Smooth 15 ms fade-in / fade-out to avoid speaker clicks
    fade_len = min(int(round(0.015 * samplerate)), n_samples // 4)
    if fade_len > 1:
        ramp = np.linspace(0.0, 1.0, fade_len, dtype=np.float64)
        signal[:fade_len] *= ramp
        signal[-fade_len:] *= ramp[::-1]

    mono = signal.astype(np.float32)
    if channels == 1:
        return mono
    return np.repeat(mono[:, np.newaxis], channels, axis=1)


def synthesize_warning_chime(
    duration_seconds: float = 2.5,
    samplerate: int = 48000,
    volume: float = 0.8,
    channels: int = 2,
) -> np.ndarray:
    """Synthesize a crisp, assertive 3-pulse warning chime (less jarring than full siren)."""
    dur = max(0.5, min(5.0, float(duration_seconds)))
    vol = max(0.0, min(1.0, float(volume)))
    n_samples = max(1, int(round(dur * samplerate)))
    t = np.arange(n_samples, dtype=np.float64) / float(samplerate)

    # Three distinct dual-harmonic alert beeps (880 Hz + 1320 Hz) spaced across the clip
    signal = np.zeros(n_samples, dtype=np.float64)
    beep_len = min(0.28, dur / 5.0)
    gap = min(0.18, dur / 8.0)
    for idx in range(3):
        start = idx * (beep_len + gap)
        end = start + beep_len
        mask = (t >= start) & (t < end)
        if not np.any(mask):
            continue
        local_t = t[mask] - start
        env = np.sin(np.pi * np.clip(local_t / beep_len, 0.0, 1.0)) ** 0.35
        tone = 0.68 * np.sin(2.0 * np.pi * 880.0 * local_t) + 0.32 * np.sin(2.0 * np.pi * 1320.0 * local_t)
        signal[mask] = tone * env

    peak = float(np.max(np.abs(signal)))
    if peak > 0.0:
        signal = (signal / peak) * 0.90 * vol

    mono = signal.astype(np.float32)
    if channels == 1:
        return mono
    return np.repeat(mono[:, np.newaxis], channels, axis=1)


def load_custom_wav_samples(
    wav_path: Path,
    target_samplerate: int,
    volume: float,
    channels: int = 2,
) -> Optional[np.ndarray]:
    """Load a user-uploaded 16-bit PCM WAV file for custom deterrent playback."""
    if not wav_path.is_file():
        return None
    with wave.open(str(wav_path), "rb") as wf:
        if wf.getsampwidth() != 2:
            raise ValueError("Custom alarm WAV must be 16-bit PCM.")
        n_ch = wf.getnchannels()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if not raw:
        return None
    arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if n_ch > 1:
        arr = arr.reshape(-1, n_ch).mean(axis=1)
    if sr != target_samplerate and sr > 0:
        from math import gcd
        from scipy.signal import resample_poly

        g = gcd(sr, target_samplerate)
        arr = resample_poly(arr.astype(np.float64), target_samplerate // g, sr // g).astype(np.float32)
    arr = np.clip(arr * max(0.0, min(1.0, float(volume))), -1.0, 1.0)
    if channels == 1:
        return arr
    return np.repeat(arr[:, np.newaxis], channels, axis=1)


def write_siren_wav(
    path: Path,
    duration_seconds: float,
    samplerate: int,
    volume: float,
    channels: int = 2,
    mode: str = "siren",
    custom_wav_path: Optional[Path] = None,
) -> Path:
    """Render the synthesized siren (or chime/custom WAV) into a 16-bit PCM WAV file."""
    samples: Optional[np.ndarray] = None
    if mode == "custom_wav" and custom_wav_path is not None:
        try:
            samples = load_custom_wav_samples(custom_wav_path, samplerate, volume, channels=channels)
        except Exception:
            samples = None
    if samples is None:
        if mode == "warning_chime":
            samples = synthesize_warning_chime(
                duration_seconds=min(duration_seconds, 2.5),
                samplerate=samplerate,
                volume=volume,
                channels=channels,
            )
        else:
            samples = synthesize_siren_waveform(
                duration_seconds=duration_seconds,
                samplerate=samplerate,
                volume=volume,
                channels=channels,
            )
    pcm_bytes = float32_to_pcm16(samples.reshape(-1))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(samplerate)
        wf.writeframes(pcm_bytes)
    return path


def _detect_playback_command(wav_path: Path) -> Optional[list[str]]:
    """Prefer native PipeWire `pw-play` so playback runs in an isolated process and never
    interferes with the active PortAudio Scarlett 2i4 capture stream."""
    if shutil.which("pw-play"):
        return ["pw-play", str(wav_path)]
    if shutil.which("paplay"):
        return ["paplay", str(wav_path)]
    if shutil.which("aplay"):
        return ["aplay", "-q", str(wav_path)]
    return None


class SirenController:
    """Thread-safe asynchronous siren player with feedback-loop trigger suppression.

    While the siren is playing—plus `cooldown_seconds` (default 2.0s) afterward—
    `is_trigger_suppressed()` returns True so the alarm's own audio cannot re-trigger
    armed zones.
    """

    def __init__(
        self,
        config: Optional[SirenConfig] = None,
        on_state_change: Optional[Callable[[dict[str, Any]], None]] = None,
        player_fn: Optional[Callable[[Path, threading.Event], None]] = None,
    ) -> None:
        cfg = config or SirenConfig()
        self._lock = threading.Lock()
        self._enabled: bool = bool(cfg.enabled)
        self._duration_seconds: float = float(cfg.duration_seconds)
        self._volume: float = float(cfg.volume)
        self._cooldown_seconds: float = float(cfg.cooldown_seconds)
        self._samplerate: int = int(cfg.samplerate)
        self._deterrence_mode: str = str(cfg.deterrence_mode)
        self._custom_wav_path: str = str(cfg.custom_wav_path or "")
        self._last_trigger_mono: float = 0.0
        self._escalation_window_seconds: float = 30.0
        self._last_played_mode: str = self._deterrence_mode
        self._test_trigger_times: list[float] = []
        self._max_tests_per_window: int = 3
        self._test_rate_window_seconds: float = 60.0

        self._on_state_change = on_state_change
        self._custom_player_fn = player_fn

        self._playing: bool = False
        self._cooldown_until: float = 0.0
        self._play_token: int = 0
        self._cancel_event: Optional[threading.Event] = None
        self._active_proc: Optional[subprocess.Popen] = None
        self._play_thread: Optional[threading.Thread] = None
        self._last_error: Optional[str] = None

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._enabled

    @property
    def playing(self) -> bool:
        with self._lock:
            return self._playing

    def is_trigger_suppressed(self, now: Optional[float] = None) -> bool:
        """Return True while siren is playing or within the post-siren cooldown window."""
        current = time.monotonic() if now is None else now
        with self._lock:
            return self._playing or current < self._cooldown_until

    def snapshot(self, now: Optional[float] = None) -> dict[str, Any]:
        """Return JSON-serializable siren state for REST / WebSocket updates."""
        current = time.monotonic() if now is None else now
        with self._lock:
            cooldown_rem = max(0.0, self._cooldown_until - current) if not self._playing else self._cooldown_seconds
            suppressed = self._playing or current < self._cooldown_until
            return {
                "enabled": self._enabled,
                "duration_seconds": round(self._duration_seconds, 1),
                "volume": round(self._volume, 2),
                "cooldown_seconds": round(self._cooldown_seconds, 1),
                "deterrence_mode": self._deterrence_mode,
                "custom_wav_path": self._custom_wav_path,
                "has_custom_wav": bool(self._custom_wav_path and Path(self._custom_wav_path).is_file()),
                "last_played_mode": self._last_played_mode,
                "playing": self._playing,
                "suppressed": suppressed,
                "cooldown_remaining": round(cooldown_rem, 2) if suppressed else 0.0,
                "last_error": self._last_error,
            }

    def update_config(
        self,
        *,
        enabled: Optional[bool] = None,
        duration_seconds: Optional[float] = None,
        volume: Optional[float] = None,
        cooldown_seconds: Optional[float] = None,
        deterrence_mode: Optional[str] = None,
        custom_wav_path: Optional[str] = None,
    ) -> dict[str, Any]:
        """Update siren settings live. Disabling while playing immediately stops playback."""
        should_stop = False
        with self._lock:
            if enabled is not None:
                self._enabled = bool(enabled)
                if not self._enabled and self._playing:
                    should_stop = True
            if duration_seconds is not None:
                self._duration_seconds = max(0.5, min(60.0, float(duration_seconds)))
            if volume is not None:
                self._volume = max(0.0, min(1.0, float(volume)))
            if cooldown_seconds is not None:
                self._cooldown_seconds = max(0.0, float(cooldown_seconds))
            if deterrence_mode is not None and deterrence_mode in VALID_DETERRENCE_MODES:
                self._deterrence_mode = deterrence_mode
            if custom_wav_path is not None:
                self._custom_wav_path = str(custom_wav_path)

        if should_stop:
            self.stop()
        else:
            self._notify()
        return self.snapshot()

    def trigger(self, reason: str = "alert", *, force: bool = False) -> bool:
        """Start asynchronous siren playback if enabled (or forced for Test Siren).

        Returns True if playback was started, False if disabled or already playing.
        """
        with self._lock:
            if not force and not self._enabled:
                return False
            if self._playing:
                return False
            duration = self._duration_seconds
            volume = self._volume
            samplerate = self._samplerate
            now_mono = time.monotonic()
            effective_mode = self._deterrence_mode
            if effective_mode == "escalate":
                if self._last_trigger_mono > 0 and (now_mono - self._last_trigger_mono) <= self._escalation_window_seconds:
                    effective_mode = "siren"
                else:
                    effective_mode = "warning_chime"
            self._last_trigger_mono = now_mono
            self._last_played_mode = effective_mode
            custom_path = Path(self._custom_wav_path) if self._custom_wav_path else None
            self._play_token += 1
            token = self._play_token
            cancel_event = threading.Event()
            self._cancel_event = cancel_event
            self._playing = True
            self._last_error = None

        thread = threading.Thread(
            target=self._playback_worker,
            args=(token, duration, samplerate, volume, effective_mode, custom_path, cancel_event),
            name=f"siren-player-{token}",
            daemon=True,
        )
        with self._lock:
            self._play_thread = thread
        thread.start()
        self._notify()
        return True

    def test(self) -> bool:
        """Immediately trigger a test siren (rate-limited to prevent suppression blinding)."""
        now_mono = time.monotonic()
        with self._lock:
            cutoff = now_mono - self._test_rate_window_seconds
            self._test_trigger_times = [t for t in self._test_trigger_times if t >= cutoff]
            if len(self._test_trigger_times) >= self._max_tests_per_window:
                return False
            self._test_trigger_times.append(now_mono)
        if self.playing:
            self.stop()
        return self.trigger(reason="test", force=True)

    def stop(self) -> bool:
        """Immediately silence the siren and enter the feedback-suppression cooldown."""
        proc: Optional[subprocess.Popen] = None
        cancel_event: Optional[threading.Event] = None
        was_playing = False

        with self._lock:
            was_playing = self._playing
            if was_playing:
                self._play_token += 1
                self._playing = False
                self._cooldown_until = time.monotonic() + self._cooldown_seconds
            proc = self._active_proc
            self._active_proc = None
            cancel_event = self._cancel_event
            self._cancel_event = None

        if cancel_event is not None:
            cancel_event.set()
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=1.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

        if was_playing:
            self._notify()
        return was_playing

    def _playback_worker(
        self,
        token: int,
        duration: float,
        samplerate: int,
        volume: float,
        mode: str,
        custom_path: Optional[Path],
        cancel_event: threading.Event,
    ) -> None:
        wav_path: Optional[Path] = None
        try:
            if cancel_event.is_set():
                return

            if self._custom_player_fn is not None:
                fd, raw_path = tempfile.mkstemp(prefix="scarlett_siren_", suffix=".wav")
                os.close(fd)
                wav_path = Path(raw_path)
                write_siren_wav(
                    wav_path,
                    duration_seconds=duration,
                    samplerate=samplerate,
                    volume=volume,
                    channels=2,
                    mode=mode,
                    custom_wav_path=custom_path,
                )
                if cancel_event.is_set():
                    return
                self._custom_player_fn(wav_path, cancel_event)
            else:
                probe_cmd = _detect_playback_command(Path("placeholder.wav"))
                if probe_cmd is not None:
                    fd, raw_path = tempfile.mkstemp(prefix="scarlett_siren_", suffix=".wav")
                    os.close(fd)
                    wav_path = Path(raw_path)
                    write_siren_wav(
                        wav_path,
                        duration_seconds=duration,
                        samplerate=samplerate,
                        volume=volume,
                        channels=2,
                        mode=mode,
                        custom_wav_path=custom_path,
                    )
                    if cancel_event.is_set():
                        return
                    cmd = _detect_playback_command(wav_path)
                    assert cmd is not None
                    self._run_subprocess(cmd, token, cancel_event)
                else:
                    self._play_sounddevice_fallback(
                        duration, samplerate, volume, mode, custom_path, cancel_event
                    )
        except Exception as exc:
            with self._lock:
                self._last_error = str(exc)
        finally:
            if wav_path is not None:
                try:
                    wav_path.unlink(missing_ok=True)
                except Exception:
                    pass

            state_changed = False
            with self._lock:
                if self._play_token == token:
                    self._playing = False
                    self._active_proc = None
                    self._cancel_event = None
                    self._cooldown_until = time.monotonic() + self._cooldown_seconds
                    state_changed = True
            if state_changed:
                self._notify()

    def _run_subprocess(
        self, cmd: list[str], token: int, cancel_event: threading.Event
    ) -> None:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        with self._lock:
            if self._play_token != token or cancel_event.is_set():
                proc.terminate()
                return
            self._active_proc = proc

        while proc.poll() is None:
            if cancel_event.wait(timeout=0.05):
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                break

        with self._lock:
            if self._active_proc is proc:
                self._active_proc = None

        if proc.returncode not in (0, None, -15, -9) and not cancel_event.is_set():
            stderr = (proc.stderr.read().decode("utf-8", errors="replace").strip() if proc.stderr else "")
            if stderr:
                with self._lock:
                    self._last_error = f"{cmd[0]} exited ({proc.returncode}): {stderr}"

    def _play_sounddevice_fallback(
        self,
        duration: float,
        samplerate: int,
        volume: float,
        mode: str,
        custom_path: Optional[Path],
        cancel_event: threading.Event,
    ) -> None:
        import sounddevice as sd

        out_channels = 2
        out_samplerate = samplerate
        try:
            out_dev = sd.query_devices(kind="output")
            max_out = int(out_dev.get("max_output_channels", 2))
            if max_out >= 1:
                out_channels = min(2, max_out)
            try:
                sd.check_output_settings(
                    channels=out_channels,
                    samplerate=out_samplerate,
                    dtype="float32",
                )
            except Exception:
                default_sr = int(out_dev.get("default_samplerate", 44100))
                if default_sr > 0:
                    out_samplerate = default_sr
        except Exception:
            pass

        samples: Optional[np.ndarray] = None
        if mode == "custom_wav" and custom_path is not None:
            try:
                samples = load_custom_wav_samples(custom_path, out_samplerate, volume, channels=out_channels)
            except Exception:
                samples = None
        if samples is None:
            if mode == "warning_chime":
                samples = synthesize_warning_chime(
                    duration_seconds=min(duration, 2.5),
                    samplerate=out_samplerate,
                    volume=volume,
                    channels=out_channels,
                )
            else:
                samples = synthesize_siren_waveform(
                    duration_seconds=duration,
                    samplerate=out_samplerate,
                    volume=volume,
                    channels=out_channels,
                )
        if samples.ndim == 1:
            samples = samples[:, np.newaxis]

        idx = 0
        total = samples.shape[0]
        done = threading.Event()

        def out_cb(outdata: np.ndarray, frames: int, time_info, status) -> None:
            nonlocal idx
            if cancel_event.is_set() or idx >= total:
                outdata.fill(0.0)
                done.set()
                raise sd.CallbackStop()
            end = min(idx + frames, total)
            chunk = samples[idx:end]
            outdata[: chunk.shape[0]] = chunk
            if chunk.shape[0] < frames:
                outdata[chunk.shape[0] :] = 0.0
                done.set()
                raise sd.CallbackStop()
            idx = end

        should_uninit = False
        if sys.platform == "win32":
            try:
                ole32 = ctypes.windll.ole32
                ole32.CoInitializeEx.restype = ctypes.c_long
                should_uninit = ole32.CoInitializeEx(None, 0) in (0, 1)
            except Exception:
                should_uninit = False

        try:
            with sd.OutputStream(
                channels=out_channels,
                samplerate=out_samplerate,
                blocksize=1024,
                dtype="float32",
                callback=out_cb,
            ):
                while not done.is_set() and not cancel_event.is_set():
                    done.wait(timeout=0.05)
        finally:
            if should_uninit:
                try:
                    ctypes.windll.ole32.CoUninitialize()
                except Exception:
                    pass

    def _notify(self) -> None:
        if self._on_state_change is not None:
            try:
                self._on_state_change(self.snapshot())
            except Exception:
                pass
