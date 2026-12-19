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
