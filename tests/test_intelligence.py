"""Tests for DSP high-pass filtering, adaptive ambient floor, YAMNet classifier, and two-stage verification."""

from __future__ import annotations

import numpy as np
import pytest

from audio_security.classifier import (
    DEFAULT_CLASS_MAP_PATH,
    DEFAULT_MODEL_PATH,
    SoundClassifier,
    evaluate_scores,
    load_class_names,
)
from audio_security.config import SmartFilterConfig, ZoneConfig
from audio_security.dsp import HighPassFilter, calculate_rms_dbfs, resample_to_16k
from audio_security.zone import ZoneMonitor, ZoneState


def test_highpass_attenuates_low_frequency_rumble():
    sr = 48000
    t = np.arange(sr, dtype=np.float64) / sr
    rumble_50hz = (0.5 * np.sin(2.0 * np.pi * 50.0 * t)).astype(np.float32)
    mid_1khz = (0.5 * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.float32)

    hpf = HighPassFilter(samplerate=sr, cutoff_hz=200.0, enabled=True)
    # Process in 1024-sample blocks like the real PortAudio stream
    out_rumble = np.concatenate([hpf.process(rumble_50hz[i : i + 1024]) for i in range(0, sr, 1024)])
    hpf.reset()
    out_mid = np.concatenate([hpf.process(mid_1khz[i : i + 1024]) for i in range(0, sr, 1024)])

    # Ignore first 2048 samples of filter settling
    attenuation_50hz = calculate_rms_dbfs(rumble_50hz[2048:]) - calculate_rms_dbfs(out_rumble[2048:])
    attenuation_1khz = abs(calculate_rms_dbfs(mid_1khz[2048:]) - calculate_rms_dbfs(out_mid[2048:]))

    assert attenuation_50hz > 20.0
    assert attenuation_1khz < 0.5


def test_resample_to_16k_length():
    samples_48k = np.zeros(48000, dtype=np.float32)
    out_16k = resample_to_16k(samples_48k, 48000)
    assert out_16k.shape == (16000,)
    assert out_16k.dtype == np.float32


def test_adaptive_ambient_floor_raises_effective_threshold():
    sr = 1000
    cfg = ZoneConfig(name="Zone 1", slug="zone1", channel_index=0, threshold_db=-35.0)
    zm = ZoneMonitor(
        cfg,
        samplerate=sr,
        highpass_enabled=False,
        adaptive_floor_enabled=True,
        min_snr_db=10.0,
    )

    # Steady -38 dBFS ambient street noise (~0.0126 amplitude)
    steady = np.full(500, 10.0 ** (-38.0 / 20.0), dtype=np.float32)
    for _ in range(4):
        events, _ = zm.process_block(steady)
        assert events == []

    # Ambient floor is ~-38 dB, so effective threshold should be ~-28 dB (higher than -35 dB)
    assert zm.ambient_db is not None
    assert zm.ambient_db == pytest.approx(-38.0, abs=0.5)
    assert zm.effective_threshold_db > -30.0

    # A -32 dBFS bump (above raw -35 dB, but < +10 dB above ambient) must NOT trigger
    mild_bump = np.full(250, 10.0 ** (-32.0 / 20.0), dtype=np.float32)
    events, _ = zm.process_block(mild_bump)
    assert events == []

    # A genuine -20 dBFS indoor sound (+18 dB above ambient) MUST trigger
    loud_spike = np.full(250, 10.0 ** (-20.0 / 20.0), dtype=np.float32)
    events, _ = zm.process_block(loud_spike)
    assert len(events) == 1
    assert events[0].kind == "ALERT"


def test_two_stage_verification_confirm_and_reject():
    sr = 1000
    cfg = ZoneConfig(
        name="Zone 1",
        slug="zone1",
        channel_index=0,
        threshold_db=-20.0,
        pre_trigger_seconds=0.5,
        post_trigger_seconds=0.5,
    )
    zm = ZoneMonitor(
        cfg,
        samplerate=sr,
        analysis_window_seconds=0.4,
        ignore_cooldown_seconds=0.5,
    )
    quiet = np.full(200, 0.001, dtype=np.float32)
    loud = np.full(200, 0.5, dtype=np.float32)

    # Trigger while AI verification is required -> enters ANALYZING, no ALERT yet
    events, clip = zm.process_block(loud, require_classification=True)
    assert events == []
    assert clip is None
    assert zm.state is ZoneState.ANALYZING
    assert zm.pop_pending_analysis() is None

    # Next 200 frames reach 400-frame analysis window -> emits AnalysisRequest
    zm.process_block(loud, require_classification=True)
    req = zm.pop_pending_analysis()
    assert req is not None
    assert req.zone_slug == "zone1"

    # Reject as street noise with discard_clip=True -> returns IGNORED and resets to IDLE
    ignored_evt = zm.reject_as_noise(
        req.token,
        label="Traffic noise, roadway noise",
        category="street_noise",
        confidence=0.82,
        discard_clip=True,
    )
    assert ignored_evt is not None
    assert ignored_evt.kind == "IGNORED"
    assert ignored_evt.classification_label == "Traffic noise, roadway noise"
    assert zm.state is ZoneState.IDLE

    # During 0.5s ignore cooldown, loud blocks do NOT immediately re-trigger
    zm.process_block(loud, require_classification=True)
    assert zm.state is ZoneState.IDLE

    # Wait out cooldown (400 more frames -> total 600 >= 500)
    zm.process_block(quiet, require_classification=True)
    zm.process_block(quiet, require_classification=True)

    # Trigger again and confirm threat -> transitions to RECORDING and emits ALERT
    zm.process_block(loud, require_classification=True)
    zm.process_block(loud, require_classification=True)
    req2 = zm.pop_pending_analysis()
    assert req2 is not None
    alert_evt = zm.confirm_threat(
        req2.token,
        label="Shatter",
        category="glass_break",
        confidence=0.91,
    )
    assert alert_evt is not None
    assert alert_evt.kind == "ALERT"
    assert alert_evt.classification_label == "Shatter"
    assert zm.state is ZoneState.RECORDING


def test_evaluate_scores_taxonomy_rules():
    names = load_class_names(DEFAULT_CLASS_MAP_PATH)
    idx_by_name = {name: i for i, name in enumerate(names)}
    cfg = SmartFilterConfig(min_confidence=0.25)

    def make_scores(**pairs: float) -> np.ndarray:
        arr = np.zeros(len(names), dtype=np.float32)
        for k, v in pairs.items():
            arr[idx_by_name[k]] = v
        return arr

    # 1. Passing car / traffic -> IGNORED
    r_traffic = evaluate_scores(
        make_scores(**{"Traffic noise, roadway noise": 0.71, "Car passing by": 0.54}),
        names,
        cfg,
    )
    assert r_traffic.allow is False
    assert r_traffic.decision == "IGNORED"
    assert r_traffic.category == "street_noise"

    # 2. Glass shatter -> TRIGGERED
    r_glass = evaluate_scores(make_scores(Shatter=0.84, Glass=0.65), names, cfg)
    assert r_glass.allow is True
    assert r_glass.decision == "TRIGGERED"
    assert r_glass.category == "glass_break"

    # 3. Glass shatter + faint background car -> security wins (TRIGGERED)
    r_mixed = evaluate_scores(
        make_scores(Shatter=0.45, **{"Car passing by": 0.40}),
        names,
        cfg,
    )
    assert r_mixed.allow is True
    assert r_mixed.category == "glass_break"

    # 4. Speech -> TRIGGERED when voices allowed, IGNORED when voices disabled + unclassified off
    r_voice = evaluate_scores(make_scores(Speech=0.78), names, cfg)
    assert r_voice.allow is True
    assert r_voice.category == "voices"

    cfg_no_voices = SmartFilterConfig(allow_voices=False, allow_unclassified=False)
    r_voice_off = evaluate_scores(make_scores(Speech=0.78), names, cfg_no_voices)
    assert r_voice_off.allow is False

    # 5. Unclassified indoor sound respects allow_unclassified flag
    r_unclass_on = evaluate_scores(make_scores(Printer=0.40), names, SmartFilterConfig(allow_unclassified=True))
    assert r_unclass_on.allow is True
    assert r_unclass_on.category == "unclassified"

    r_unclass_off = evaluate_scores(make_scores(Printer=0.40), names, SmartFilterConfig(allow_unclassified=False))
    assert r_unclass_off.allow is False


def test_real_yamnet_onnx_model_loads_and_runs():
    clf = SoundClassifier(config=SmartFilterConfig(), load_model=True, auto_download=True)
    assert DEFAULT_MODEL_PATH.is_file()
    snap = clf.snapshot()
    assert snap["model_loaded"] is True
    assert snap["load_error"] is None

    # Run inference on 1s of 48 kHz low-level pink-like noise
    rng = np.random.default_rng(42)
    noise = (rng.standard_normal(48000) * 0.05).astype(np.float32)
    res = clf.classify(noise, samplerate=48000)
    assert res.decision in ("TRIGGERED", "IGNORED")
    assert res.inference_ms >= 0.0
    assert len(res.top_classes) > 0


def test_piezo_contact_instant_mode_triggers_on_short_peak():
    sr = 10000
    # 500-sample block (50ms) containing a single 2ms sharp spike (peak = -6 dBFS, RMS ~ -20 dBFS)
    tap_block = np.zeros(500, dtype=np.float32)
    tap_block[100:120] = 0.5  # peak = -6 dBFS, rms = 0.5 * sqrt(20/500) = 0.1 (-20 dBFS)

    # In microphone mode with -12 dBFS threshold, RMS (-20 dBFS) does NOT trigger
    mic_zone = ZoneMonitor(
        ZoneConfig(name="Zone 1", slug="zone1", channel_index=0, threshold_db=-12.0, sensor_mode="microphone"),
        samplerate=sr,
        highpass_enabled=False,
    )
    events, _ = mic_zone.process_block(tap_block, require_classification=True)
    assert events == []
    assert mic_zone.state is ZoneState.IDLE

    # In piezo contact mode with the same -12 dBFS threshold, Peak (-6 dBFS) triggers INSTANTLY
    # and bypasses airborne YAMNet (goes straight to RECORDING + ALERT)
    piezo_zone = ZoneMonitor(
        ZoneConfig(name="Zone 2", slug="zone2", channel_index=1, threshold_db=-12.0, sensor_mode="contact"),
        samplerate=sr,
        highpass_enabled=False,
    )
    events, _ = piezo_zone.process_block(tap_block, require_classification=True)
    assert len(events) == 1
    assert events[0].kind == "ALERT"
    assert events[0].classification_label == "Piezo contact impact"
    assert piezo_zone.state is ZoneState.RECORDING
    assert piezo_zone.pop_pending_analysis() is None


def test_piezo_contact_tamper_requires_two_distinct_hits():
    sr = 1000  # 100 samples = 100 ms
    piezo_zone = ZoneMonitor(
        ZoneConfig(name="Zone 2", slug="zone2", channel_index=1, threshold_db=-12.0, sensor_mode="contact_tamper"),
        samplerate=sr,
        highpass_enabled=False,
    )
    quiet = np.zeros(100, dtype=np.float32)
    tap = np.zeros(100, dtype=np.float32)
    tap[10:15] = 0.5  # sharp spike (-6 dBFS)

    # 1st tap (at 100 ms) -> does NOT trigger yet
    events, _ = piezo_zone.process_block(tap, require_classification=True)
    assert events == []
    assert piezo_zone.state is ZoneState.IDLE

    # Immediate ringing within 100 ms (<120 ms refractory) -> debounced, still does NOT trigger
    events, _ = piezo_zone.process_block(tap, require_classification=True)
    assert events == []
    assert piezo_zone.state is ZoneState.IDLE

    # Wait 100 ms quiet, then 2nd distinct tap (total gap 200 ms >= 120 ms, within 2s) -> TRIGGERS!
    piezo_zone.process_block(quiet, require_classification=True)
    events, _ = piezo_zone.process_block(tap, require_classification=True)
    assert len(events) == 1
    assert events[0].kind == "ALERT"
    assert events[0].classification_label == "Repeated door/window tamper"
    assert piezo_zone.state is ZoneState.RECORDING


def test_learned_ignore_sound_embedding_persists_and_suppresses(tmp_path):
    store_path = tmp_path / "ignored_sounds.json"
    clf = SoundClassifier(
        config=SmartFilterConfig(custom_ignore_threshold=0.80),
        ignored_sounds_path=store_path,
        load_model=True,
    )
    t = np.arange(48000, dtype=np.float64) / 48000.0
    sample = (0.3 * np.sin(2.0 * np.pi * 660.0 * t) + 0.15 * np.sin(2.0 * np.pi * 1320.0 * t)).astype(np.float32)

    first = clf.classify(sample, samplerate=48000)
    assert first.event_id

    learned = clf.learn_ignore_from_event(first.event_id, label="Kitchen Appliance")
    assert learned["label"] == "Kitchen Appliance"
    assert store_path.is_file()

    second = clf.classify(sample, samplerate=48000)
    assert second.allow is False
    assert second.decision == "IGNORED"
    assert second.category == "custom_ignored"
    assert "Kitchen Appliance" in second.label

    # Reload from disk and verify learned sound still suppresses
    clf_reloaded = SoundClassifier(
        config=SmartFilterConfig(custom_ignore_threshold=0.80),
        ignored_sounds_path=store_path,
        load_model=True,
    )
    assert len(clf_reloaded.list_ignored_sounds()) == 1
    third = clf_reloaded.classify(sample, samplerate=48000)
    assert third.category == "custom_ignored"

    assert clf_reloaded.delete_ignored_sound(learned["id"]) is True
    assert clf_reloaded.list_ignored_sounds() == []
