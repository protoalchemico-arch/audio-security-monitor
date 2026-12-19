"""Unit tests for DSP, ZoneMonitor, ClipWriter, SirenController, and device discovery."""

from __future__ import annotations

import threading
import time
import wave
from pathlib import Path

import numpy as np
import pytest

from audio_security import device as device_mod
from audio_security.config import ZoneConfig
from audio_security.dsp import calculate_peak_dbfs, calculate_rms_dbfs, float32_to_pcm16
from audio_security.recorder import ClipWriter
from audio_security.siren import SirenConfig, SirenController, synthesize_siren_waveform
from audio_security.zone import ZoneMonitor, ZoneState


def test_dsp_levels_and_pcm16():
    silence = np.zeros(1024, dtype=np.float32)
    assert calculate_rms_dbfs(silence) <= -200.0
    assert calculate_peak_dbfs(silence) <= -200.0

    # Full-scale square wave has RMS = 0 dBFS and peak = 0 dBFS
    full = np.ones(1024, dtype=np.float32)
    assert calculate_rms_dbfs(full) == pytest.approx(0.0, abs=1e-4)
    assert calculate_peak_dbfs(full) == pytest.approx(0.0, abs=1e-4)

    pcm = float32_to_pcm16(np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float32))
    values = np.frombuffer(pcm, dtype="<i2")
    assert list(values) == [-32767, -32767, 0, 32767, 32767]


def test_zone_monitor_pre_post_and_suppression():
    sr = 1000
    cfg = ZoneConfig(
        name="Zone 1",
        slug="zone1",
        channel_index=0,
        threshold_db=-20.0,
        pre_trigger_seconds=0.5,
        post_trigger_seconds=0.5,
        max_clip_seconds=5.0,
    )
    zm = ZoneMonitor(cfg, samplerate=sr)
    quiet = np.full(250, 0.001, dtype=np.float32)
    loud = np.full(250, 0.5, dtype=np.float32)

    # Feed 3 quiet blocks (750 frames); pre-buffer should cap to 500 frames
    for _ in range(3):
        events, clip = zm.process_block(quiet)
        assert events == []
        assert clip is None
        assert zm.state is ZoneState.IDLE

    # Suppressed loud block must NOT trigger
    events, clip = zm.process_block(loud, suppress_triggers=True)
    assert events == []
    assert clip is None
    assert zm.state is ZoneState.IDLE

    # Real loud block triggers ALERT and switches to RECORDING
    events, clip = zm.process_block(loud)
    assert len(events) == 1
    assert events[0].kind == "ALERT"
    assert clip is None
    assert zm.state is ZoneState.RECORDING

    # Two quiet blocks (500 frames) complete the 0.5s post-trigger window
    events1, clip1 = zm.process_block(quiet)
    assert events1 == []
    assert clip1 is None
    events2, clip2 = zm.process_block(quiet)
    assert len(events2) == 1
    assert events2[0].kind == "CLIP_END"
    assert clip2 is not None
    assert zm.state is ZoneState.IDLE
    # 500 pre + 250 trigger + 500 post = 1250 frames (1.25s)
    assert clip2.samples.size == 1250
    assert clip2.duration_seconds == pytest.approx(1.25, abs=1e-3)


def test_zone_disarm_flushes_active_clip():
    sr = 1000
    cfg = ZoneConfig(name="Zone 2", slug="zone2", channel_index=1, threshold_db=-20.0)
    zm = ZoneMonitor(cfg, samplerate=sr)
    loud = np.full(250, 0.5, dtype=np.float32)

    events, _ = zm.process_block(loud)
    assert events and events[0].kind == "ALERT"
    assert zm.state is ZoneState.RECORDING

    partial = zm.set_armed(False)
    assert partial is not None
    assert zm.state is ZoneState.IDLE
    assert zm.armed is False


def test_clip_writer_saves_valid_wav(tmp_path: Path):
    sr = 16000
    cfg = ZoneConfig(
        name="Zone 1",
        slug="zone1",
        channel_index=0,
        threshold_db=-20.0,
        pre_trigger_seconds=0.1,
        post_trigger_seconds=0.1,
    )
    zm = ZoneMonitor(cfg, samplerate=sr)
    zm.process_block(np.full(1600, 0.5, dtype=np.float32))
    _, clip = zm.process_block(np.zeros(1600, dtype=np.float32))
    assert clip is not None

    saved_paths: list[Path] = []
    writer = ClipWriter(tmp_path, on_saved=lambda s: saved_paths.append(s.path))
    writer.start()
    assert writer.enqueue(clip) is True
    writer.stop()

    assert len(saved_paths) == 1
    wav_path = saved_paths[0]
    assert wav_path.exists()
    with wave.open(str(wav_path), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == sr
        assert wf.getnframes() == clip.samples.size


def test_siren_waveform_and_controller_lifecycle():
    wave_arr = synthesize_siren_waveform(duration_seconds=0.5, samplerate=16000, volume=0.5, channels=2)
    assert wave_arr.shape == (8000, 2)
    assert wave_arr.dtype == np.float32
    assert float(np.max(np.abs(wave_arr))) <= 0.5

    started_evt = threading.Event()
    stopped_evt = threading.Event()

    def fake_player(wav_path: Path, cancel: threading.Event) -> None:
        assert wav_path.exists()
        started_evt.set()
        cancel.wait(timeout=2.0)
        stopped_evt.set()

    siren = SirenController(
        config=SirenConfig(enabled=True, duration_seconds=2.0, volume=0.6, cooldown_seconds=0.3),
        player_fn=fake_player,
    )
    assert siren.trigger(reason="zone1") is True
    assert started_evt.wait(timeout=1.0)
    assert siren.playing is True
    assert siren.is_trigger_suppressed() is True

    # Already playing -> second trigger is ignored
    assert siren.trigger(reason="zone2") is False

    # Stopping enters cooldown suppression
    assert siren.stop() is True
    assert stopped_evt.wait(timeout=1.0)
    assert siren.playing is False
    assert siren.is_trigger_suppressed() is True
    time.sleep(0.35)
    assert siren.is_trigger_suppressed() is False


def test_device_resolution_windows_prefers_focusrite_wasapi(monkeypatch):
    fake_hostapis = [
        {"name": "MME"},
        {"name": "Windows DirectSound"},
        {"name": "Windows WASAPI"},
    ]
    fake_devices = [
        {
            "name": "Built-in Microphone",
            "hostapi": 2,
            "max_input_channels": 2,
            "default_samplerate": 48000.0,
        },
        {
            "name": "Analogue 1 + 2 (Focusrite USB Audio)",
            "hostapi": 0,
            "max_input_channels": 2,
            "default_samplerate": 48000.0,
        },
        {
            "name": "Analogue 1 + 2 (Focusrite USB Audio)",
            "hostapi": 2,
            "max_input_channels": 2,
            "default_samplerate": 48000.0,
        },
    ]
    monkeypatch.setattr(device_mod.sys, "platform", "win32")
    monkeypatch.setattr(device_mod.sd, "query_hostapis", lambda: fake_hostapis)
    monkeypatch.setattr(device_mod.sd, "query_devices", lambda: fake_devices)

    selected = device_mod.resolve_input_device(selector=None, min_channels=2)
    assert selected.index == 2
    assert selected.hostapi == "Windows WASAPI"
    assert "Focusrite" in selected.name
