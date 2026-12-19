"""Security regression tests for audit pass 1 & pass 2 findings."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from audio_security.cli import build_parser
from audio_security.config import MonitorConfig
from audio_security.engine import AudioSecurityMonitor
from audio_security.siren import SirenConfig, SirenController
from audio_security.web import create_app


def _make_secured_app(tmp_path: Path, token: str = "super-secret-audit-token-12345"):
    cfg = MonitorConfig(recordings_dir=tmp_path, show_meter=False)
    siren = SirenController(
        config=SirenConfig(enabled=True, duration_seconds=1.0, volume=0.5, cooldown_seconds=0.1),
        player_fn=lambda _p, c: c.wait(timeout=0.05),
    )
    monitor = AudioSecurityMonitor(config=cfg, siren=siren)
    return create_app(config=cfg, monitor=monitor, autostart=False, api_token=token)


def test_cli_defaults_to_loopback_only_no_lan_https():
    args = build_parser().parse_args([])
    assert args.host == "127.0.0.1"
    assert args.enable_lan_https is False


def test_all_http_routes_require_authentication(tmp_path: Path):
    app = _make_secured_app(tmp_path)
    with TestClient(app) as client:
        # Unauthenticated GET routes
        for path in (
            "/",
            "/phone",
            "/static/app.js",
            "/api/status",
            "/api/devices",
            "/api/recordings",
            "/api/phone-info",
            "/api/phone-qr",
        ):
            r = client.get(path)
            assert r.status_code == 401, f"Expected 401 for unauthenticated GET {path}, got {r.status_code}"

        # Unauthenticated mutating routes
        post_cases = [
            ("/api/zones", {"name": "Rogue", "channel_index": 0}),
            ("/api/zones/zone1/threshold", {"threshold_db": -10.0}),
            ("/api/zones/zone1/armed", {"armed": False}),
            ("/api/zones/zone1/mode", {"sensor_mode": "contact"}),
            ("/api/siren/config", {"enabled": False}),
            ("/api/siren/test", {}),
            ("/api/siren/stop", {}),
            ("/api/smart-filter/config", {"enabled": False}),
            ("/api/security/mode", {"mode": "DISARMED"}),
            ("/api/security/config", {"pin_code": ""}),
            ("/api/notifications/config", {"enabled": True}),
            ("/api/notifications/test", {}),
            ("/api/sensors/event", {"sensor": "x", "event": "y"}),
            ("/api/reconnect", {}),
        ]
        for path, body in post_cases:
            r = client.post(path, json=body)
            assert r.status_code == 401, f"Expected 401 for unauthenticated POST {path}, got {r.status_code}"

        assert client.delete("/api/zones/zone1").status_code == 401
        assert client.delete("/api/recordings/fake.wav").status_code == 401

        # Wrong token is rejected
        r_bad = client.get("/api/status", headers={"Authorization": "Bearer wrong-token"})
        assert r_bad.status_code == 401

        # Login with wrong token fails, login with right token sets HttpOnly session cookie
        assert client.post("/api/auth/login", json={"token": "wrong"}).status_code == 401
        r_login = client.post("/api/auth/login", json={"token": app.state.api_token})
        assert r_login.status_code == 200
        assert "httponly" in r_login.headers.get("set-cookie", "").lower()
        assert "samesite=strict" in r_login.headers.get("set-cookie", "").lower()

        # Subsequent requests succeed using the session cookie
        assert client.get("/api/status").status_code == 200
        assert client.get("/").status_code == 200

        # Logout clears session
        assert client.post("/api/auth/logout").status_code == 200
        assert client.get("/api/status").status_code == 401


def test_all_websockets_require_auth_and_same_origin(tmp_path: Path):
    app = _make_secured_app(tmp_path)
    with TestClient(app) as client:
        for ws_path in ("/ws", "/ws/remote-mic", "/ws/listen/zone1"):
            with pytest.raises(WebSocketDisconnect) as exc_info:
                with client.websocket_connect(ws_path):
                    pass
            assert exc_info.value.code == 1008

        # Cross-origin WebSocket must be rejected even with a valid token
        with pytest.raises(WebSocketDisconnect) as exc_info:
            with client.websocket_connect(
                f"/ws?token={app.state.api_token}",
                headers={"Origin": "https://evil.example.com"},
            ):
                pass
        assert exc_info.value.code == 1008

        # Valid token + matching origin succeeds
        with client.websocket_connect(
            f"/ws?token={app.state.api_token}",
            headers={"Origin": "http://testserver"},
        ) as ws:
            msg = ws.receive_json()
            assert msg["type"] == "init"


def test_pin_fail_closed_current_pin_and_hashed_persistence(tmp_path: Path):
    from audio_security.settings import load_settings

    settings_file = tmp_path / "settings.json"
    cfg = MonitorConfig(recordings_dir=tmp_path, show_meter=False)
    siren = SirenController(
        config=SirenConfig(enabled=True, duration_seconds=1.0, volume=0.5, cooldown_seconds=0.1),
        player_fn=lambda _p, c: c.wait(timeout=0.05),
    )
    monitor = AudioSecurityMonitor(config=cfg, siren=siren)
    app = create_app(
        config=cfg,
        monitor=monitor,
        autostart=False,
        settings_path=settings_file,
        api_token="pin-test-token-1234567890",
    )

    with TestClient(app, headers={"Authorization": f"Bearer {app.state.api_token}"}) as client:
        # 1. Refuses DISARMED when no PIN is configured
        r_no_pin = client.post("/api/security/mode", json={"mode": "DISARMED", "pin": ""})
        assert r_no_pin.status_code == 403
        assert "no security pin" in r_no_pin.json()["detail"].lower()

        # 2. Rejects empty, too-short, or oversized PINs (no silent truncation)
        assert client.post("/api/security/config", json={"pin_code": ""}).status_code == 400
        assert client.post("/api/security/config", json={"pin_code": "123"}).status_code == 400
        assert client.post("/api/security/config", json={"pin_code": "a" * 33}).status_code == 400

        # 3. Initial PIN setup succeeds and is stored hashed (never plaintext)
        assert client.post("/api/security/config", json={"pin_code": "987654"}).status_code == 200
        raw_settings = settings_file.read_text(encoding="utf-8")
        assert "987654" not in raw_settings
        assert "pbkdf2_sha256$" in raw_settings

        # 4. Cannot clear or overwrite PIN without current_pin
        assert client.post("/api/security/config", json={"pin_code": ""}).status_code == 403
        assert client.post("/api/security/config", json={"pin_code": "111111"}).status_code == 403
        assert (
            client.post("/api/security/config", json={"pin_code": "111111", "current_pin": "wrong"}).status_code
            == 403
        )

        # 5. Rotating PIN with valid current_pin works; old PIN rejected, new PIN disarms
        assert (
            client.post("/api/security/config", json={"pin_code": "246810", "current_pin": "987654"}).status_code
            == 200
        )
        assert client.post("/api/security/mode", json={"mode": "DISARMED", "pin": "987654"}).status_code == 403
        assert client.post("/api/security/mode", json={"mode": "DISARMED", "pin": "246810"}).status_code == 200

        # 6. Malformed schedule times are rejected
        assert client.post("/api/security/config", json={"schedule_arm_time": "99:99"}).status_code == 400
        assert client.post("/api/security/config", json={"schedule_disarm_time": "abcde"}).status_code == 400

    # 7. Corrupted settings.json raises ValueError instead of silently resetting security config
    bad_file = tmp_path / "corrupt.json"
    bad_file.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError):
        load_settings(bad_file)


def test_notifier_url_ssrf_allowlist_and_wav_confirmation(tmp_path: Path):
    app = _make_secured_app(tmp_path)
    with TestClient(app, headers={"Authorization": f"Bearer {app.state.api_token}"}) as client:
        # Reject non-HTTPS, attacker domains, metadata/loopback IPs, embedded creds, and lookalike hosts
        bad_ntfy = [
            "http://ntfy.sh/topic",
            "https://evil.example.com/exfil",
            "https://ntfy.sh.evil.com/topic",
            "https://127.0.0.1/topic",
            "https://169.254.169.254/latest/meta-data",
            "https://user:pass@ntfy.sh/topic",
            "https://ntfy.sh:8443/topic",
            "https://ntfy.sh/",
        ]
        for url in bad_ntfy:
            r = client.post("/api/notifications/config", json={"ntfy_url": url})
            assert r.status_code == 400, f"Should reject bad ntfy_url {url!r}"

        bad_discord = [
            "http://discord.com/api/webhooks/123/abc",
            "https://evil.com/api/webhooks/123/abc",
            "https://discord.com/not-a-webhook",
            "https://discord.com/api/webhooks/../../admin",
        ]
        for url in bad_discord:
            r = client.post("/api/notifications/config", json={"discord_webhook_url": url})
            assert r.status_code == 400, f"Should reject bad discord_webhook_url {url!r}"

        # Reject malformed Telegram bot token (prevents URL/path injection) and non-numeric chat_id
        assert client.post("/api/notifications/config", json={"telegram_bot_token": "../evil"}).status_code == 400
        assert client.post("/api/notifications/config", json={"telegram_chat_id": "abc"}).status_code == 400

        # Enabling attach_wav requires explicit confirm_attach_wav=True
        assert client.post("/api/notifications/config", json={"attach_wav": True}).status_code == 400

        # Valid allowlisted HTTPS destinations + explicit WAV confirmation succeed
        r_ok = client.post(
            "/api/notifications/config",
            json={
                "enabled": True,
                "ntfy_url": "https://ntfy.sh/my-home-alarm",
                "discord_webhook_url": "https://discord.com/api/webhooks/123456789/abcdefTOKEN",
                "telegram_bot_token": "123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZ_12345",
                "telegram_chat_id": "-100123456789",
                "attach_wav": True,
                "confirm_attach_wav": True,
            },
        )
        assert r_ok.status_code == 200
        body = r_ok.json()
        assert body["has_ntfy"] is True
        assert body["has_discord"] is True
        assert body["has_telegram"] is True
        assert body["attach_wav"] is True


def test_high_zone_bounds_and_remote_audio_validation(tmp_path: Path):
    import numpy as np
    from audio_security.config import ZoneConfig
    from audio_security.engine import MAX_REMOTE_ZONES

    # ZoneConfig bounds
    with pytest.raises(ValueError):
        ZoneConfig(name="Bad", slug="bad", channel_index=999)
    with pytest.raises(ValueError):
        ZoneConfig(name="Bad", slug="bad", channel_index=0, pre_trigger_seconds=120.0)
    z_clamped = ZoneConfig(name="Clamp", slug="clamp", channel_index=0, threshold_db=500.0)
    assert z_clamped.threshold_db == 0.0
    z_low = ZoneConfig(name="ClampLow", slug="clow", channel_index=0, threshold_db=-500.0)
    assert z_low.threshold_db == -120.0

    cfg = MonitorConfig(recordings_dir=tmp_path, show_meter=False)
    monitor = AudioSecurityMonitor(config=cfg)

    # Live sensor_mode allowlist enforced at engine boundary
    with pytest.raises(ValueError):
        monitor.set_zone_sensor_mode("zone1", "invalid_mode")

    # Remote threshold clamped and non-finite chunks rejected without poisoning ambient floor
    snap = monitor.register_remote_zone(name="Phone", samplerate=16000, threshold_db=1e9)
    assert snap["threshold_db"] == 0.0
    slug = snap["slug"]

    bad_audio = np.array([0.1, float("nan"), float("inf"), 0.2], dtype=np.float32)
    monitor.feed_remote_audio(slug, bad_audio)
    zm = monitor._find_zone(slug)
    assert zm.ambient_db is None or np.isfinite(zm.ambient_db)
    monitor.unregister_remote_zone(slug)

    # Cap on concurrent remote zones
    slugs = []
    for i in range(MAX_REMOTE_ZONES):
        s = monitor.register_remote_zone(name=f"P{i}", samplerate=16000)
        slugs.append(s["slug"])
    with pytest.raises(ValueError, match="Maximum"):
        monitor.register_remote_zone(name="OverflowPhone", samplerate=16000)
    for s in slugs:
        monitor.unregister_remote_zone(s)


def test_high_analysis_queue_overflow_failsafe_and_listen_cleanup(tmp_path: Path):
    import numpy as np
    from audio_security.zone import AnalysisRequest, ZoneState
    from datetime import datetime

    cfg = MonitorConfig(recordings_dir=tmp_path, show_meter=False)
    monitor = AudioSecurityMonitor(config=cfg)

    # 128-bit listen-in token and leak cleanup on remove_zone
    z3 = monitor.add_zone(name="Extra", channel_index=2)
    sub_id, _q = monitor.subscribe_listen(z3["slug"])
    assert len(sub_id) >= 20
    assert z3["slug"] in monitor._listen_subs
    monitor.remove_zone(z3["slug"])
    assert z3["slug"] not in monitor._listen_subs

    # Simulate a saturated analysis queue (isolated from background consumer) to test overflow fail-safe
    import queue as _queue

    dummy_req = AnalysisRequest(
        token=0,
        zone_slug="zone1",
        zone_name="Zone 1",
        channel_index=0,
        samplerate=16000,
        timestamp=datetime.now(),
        rms_db=-10.0,
        peak_db=-6.0,
        threshold_db=-35.0,
        samples=np.zeros(16, dtype=np.float32),
    )
    full_q: _queue.Queue[AnalysisRequest] = _queue.Queue(maxsize=1)
    full_q.put_nowait(dummy_req)
    monitor._analysis_queue = full_q

    zm = monitor._find_zone("zone1")
    zm.configure_dsp(highpass_enabled=False, adaptive_floor_enabled=False, analysis_window_seconds=0.02)
    loud = np.full(2048, 0.5, dtype=np.float32)
    zm.process_block(loud, require_classification=True)
    req = zm.pop_pending_analysis()
    assert req is not None
    monitor._enqueue_analysis(zm, req)

    assert monitor.dropped_analyses >= 1
    assert zm.state is ZoneState.RECORDING
    assert monitor._event_queue.qsize() >= 1


def test_high_siren_test_rate_limit(tmp_path: Path):
    app = _make_secured_app(tmp_path)
    with TestClient(app, headers={"Authorization": f"Bearer {app.state.api_token}"}) as client:
        for _ in range(3):
            r = client.post("/api/siren/test")
            assert r.status_code == 200
            client.post("/api/siren/stop")
        # 4th forced test within the 60s window must be rate-limited
        r4 = client.post("/api/siren/test")
        assert r4.status_code == 429


def test_medium_nan_guard_ambient_reset_and_classifier_whitelist(tmp_path: Path):
    import numpy as np
    from audio_security.classifier import SoundClassifier
    from audio_security.config import SmartFilterConfig, ZoneConfig
    from audio_security.zone import ZoneMonitor

    zm = ZoneMonitor(
        ZoneConfig(name="Z1", slug="z1", channel_index=0, threshold_db=-30.0),
        samplerate=1000,
        adaptive_floor_enabled=True,
        min_snr_db=10.0,
    )
    steady = np.full(500, 0.01, dtype=np.float32)
    zm.process_block(steady)
    baseline = zm.ambient_db
    assert baseline is not None and np.isfinite(baseline)

    # Feeding NaN/Inf must not poison ambient_db
    zm.process_block(np.array([float("nan"), float("inf"), 0.5], dtype=np.float32))
    assert zm.ambient_db == baseline

    # Explicit reset clears ambient floor
    zm.reset_ambient_floor()
    assert zm.ambient_db is None

    # Classifier config whitelist rejects unknown attributes and wrong types
    clf = SoundClassifier(config=SmartFilterConfig(), load_model=False)
    assert clf.snapshot()["degraded_mode"] is True
    with pytest.raises(ValueError):
        clf.update_config(arbitrary_attr=123)
    with pytest.raises(TypeError):
        clf.update_config(enabled="not-a-bool")
    with pytest.raises(TypeError):
        clf.update_config(highpass_hz=True)


def test_medium_clip_retention_evicts_oldest_and_console_strips_ansi(tmp_path: Path):
    import io
    import numpy as np
    from datetime import datetime
    from audio_security.console import ConsoleReporter
    from audio_security.recorder import ClipWriter
    from audio_security.zone import ClipData, ZoneEvent

    writer = ClipWriter(tmp_path, max_files=2)
    writer.ensure_running()
    for i in range(4):
        clip = ClipData(
            zone_name="Zone 1",
            zone_slug="zone1",
            channel_index=0,
            samplerate=8000,
            triggered_at=datetime(2026, 12, 19, 12, 0, i),
            trigger_rms_db=-10.0,
            max_rms_db=-10.0,
            peak_db=-6.0,
            samples=np.zeros(800, dtype=np.float32),
        )
        writer.enqueue(clip)
    writer.stop()

    remaining = list(tmp_path.glob("*.wav"))
    assert len(remaining) == 2

    # Console strips ANSI escape codes from user-controlled zone names
    buf = io.StringIO()
    rep = ConsoleReporter(show_meter=False, stream=buf)
    rep.report_event(
        ZoneEvent(
            kind="ALERT",
            zone_name="Evil\x1b[31mZone\x1b[0m",
            zone_slug="evil",
            channel_index=0,
            timestamp=datetime.now(),
            rms_db=-10.0,
            peak_db=-5.0,
            threshold_db=-35.0,
        )
    )
    out = buf.getvalue()
    assert "\x1b[" not in out
    assert "EvilZone" in out
