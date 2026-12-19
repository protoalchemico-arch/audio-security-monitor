"""API and WebSocket tests for the FastAPI dashboard backend."""

from __future__ import annotations

import threading
import wave
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from audio_security.config import MonitorConfig
from audio_security.dsp import float32_to_pcm16
from audio_security.engine import AudioSecurityMonitor
from audio_security.siren import SirenConfig, SirenController
from audio_security.web import create_app


def _write_dummy_wav(path: Path, samplerate: int = 16000, seconds: float = 0.5) -> None:
    samples = np.zeros(int(samplerate * seconds), dtype=np.float32)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(samplerate)
        wf.writeframes(float32_to_pcm16(samples))


def _make_test_app(tmp_path: Path):
    cfg = MonitorConfig(recordings_dir=tmp_path, show_meter=False)

    def silent_player(_wav_path: Path, cancel: threading.Event) -> None:
        cancel.wait(timeout=0.05)

    siren = SirenController(
        config=SirenConfig(enabled=True, duration_seconds=2.0, volume=0.7, cooldown_seconds=0.1),
        player_fn=silent_player,
    )
    monitor = AudioSecurityMonitor(config=cfg, siren=siren)
    return create_app(
        config=cfg,
        monitor=monitor,
        autostart=False,
        telemetry_hz=20.0,
        api_token="test-secret-token-1234567890",
    )


def _auth_client(app) -> TestClient:
    return TestClient(app, headers={"Authorization": f"Bearer {app.state.api_token}"})


def test_dashboard_and_static_assets(tmp_path: Path):
    app = _make_test_app(tmp_path)
    with _auth_client(app) as client:
        resp = client.get("/")
        assert resp.status_code == 200
        assert "Audio Security Monitor" in resp.text

        assert client.get("/static/app.js").status_code == 200
        assert client.get("/static/styles.css").status_code == 200


def test_zone_and_siren_rest_endpoints(tmp_path: Path):
    app = _make_test_app(tmp_path)
    with _auth_client(app) as client:
        status = client.get("/api/status").json()
        assert len(status["zones"]) == 2
        assert status["siren"]["enabled"] is True

        r = client.post("/api/zones/zone1/threshold", json={"threshold_db": -22.5})
        assert r.status_code == 200
        assert r.json()["threshold_db"] == -22.5

        r = client.post("/api/zones/zone2/armed", json={"armed": False})
        assert r.status_code == 200
        assert r.json()["armed"] is False

        r = client.post("/api/zones/zone2/mode", json={"sensor_mode": "contact"})
        assert r.status_code == 200
        assert r.json()["sensor_mode"] == "contact"
        assert r.json()["detection_metric"] == "PEAK"

        assert client.post("/api/zones/unknown/armed", json={"armed": True}).status_code == 404

        r = client.post("/api/siren/config", json={"duration_seconds": 8.0, "volume": 0.4})
        assert r.status_code == 200
        body = r.json()
        assert body["duration_seconds"] == 8.0
        assert body["volume"] == 0.4

        r = client.post("/api/siren/test")
        assert r.status_code == 200
        assert "siren" in r.json()

        r = client.post("/api/siren/stop")
        assert r.status_code == 200
        assert r.json()["siren"]["playing"] is False

        r = client.post(
            "/api/smart-filter/config",
            json={
                "highpass_hz": 250.0,
                "min_snr_db": 12.0,
                "allow_voices": False,
                "discard_ignored_clips": False,
            },
        )
        assert r.status_code == 200
        sf_body = r.json()
        assert sf_body["highpass_hz"] == 250.0
        assert sf_body["min_snr_db"] == 12.0
        assert sf_body["allow_voices"] is False
        assert sf_body["discard_ignored_clips"] is False


def test_recordings_list_play_download_delete_and_security(tmp_path: Path):
    clip_name = "20261211_140512_123_zone1_peakm12.3dB.wav"
    _write_dummy_wav(tmp_path / clip_name, samplerate=16000, seconds=0.5)

    app = _make_test_app(tmp_path)
    with _auth_client(app) as client:
        data = client.get("/api/recordings").json()
        assert len(data["recordings"]) == 1
        rec = data["recordings"][0]
        assert rec["filename"] == clip_name
        assert rec["zone_slug"] == "zone1"
        assert rec["zone_name"] == "Zone 1"
        assert rec["peak_db"] == -12.3
        assert rec["duration_seconds"] == 0.5
        assert rec["play_url"].endswith(clip_name)
        assert "download=1" in rec["download_url"]

        play_resp = client.get(rec["play_url"])
        assert play_resp.status_code == 200
        assert play_resp.headers["content-type"].startswith("audio/wav")

        dl_resp = client.get(rec["download_url"])
        assert dl_resp.status_code == 200
        assert "attachment" in dl_resp.headers.get("content-disposition", "")

        # Path traversal must be rejected
        assert client.get("/api/recordings/..%5Csecret.wav").status_code == 400
        assert client.delete("/api/recordings/not_a_wav.txt").status_code == 400

        del_resp = client.delete(f"/api/recordings/{clip_name}")
        assert del_resp.status_code == 200
        assert del_resp.json()["deleted"] is True
        assert not (tmp_path / clip_name).exists()


def test_websocket_init_and_live_updates(tmp_path: Path):
    app = _make_test_app(tmp_path)
    with _auth_client(app) as client:
        with client.websocket_connect("/ws") as ws:
            init_msg = ws.receive_json()
            assert init_msg["type"] == "init"
            assert "status" in init_msg
            assert len(init_msg["status"]["zones"]) == 2

            ws.send_json({"type": "set_threshold", "slug": "zone1", "threshold_db": -18.0})
            for _ in range(10):
                msg = ws.receive_json()
                if msg["type"] == "zones_updated":
                    z1 = next(z for z in msg["zones"] if z["slug"] == "zone1")
                    assert z1["threshold_db"] == -18.0
                    break
            else:
                raise AssertionError("Did not receive zones_updated message")

            ws.send_json({"type": "set_siren_config", "enabled": False, "volume": 0.25})
            for _ in range(10):
                msg = ws.receive_json()
                if msg["type"] == "siren_updated":
                    assert msg["siren"]["enabled"] is False
                    assert msg["siren"]["volume"] == 0.25
                    break
            else:
                raise AssertionError("Did not receive siren_updated message")

            ws.send_json({"type": "set_smart_filter_config", "highpass_hz": 300.0, "min_confidence": 0.4})
            for _ in range(10):
                msg = ws.receive_json()
                if msg["type"] == "smart_filter_updated":
                    assert msg["smart_filter"]["highpass_hz"] == 300.0
                    assert msg["smart_filter"]["min_confidence"] == 0.4
                    break
            else:
                raise AssertionError("Did not receive smart_filter_updated message")


def test_dynamic_multi_zone_and_devices_endpoints(tmp_path: Path):
    from audio_security.cli import build_config, build_parser

    # Verify CLI --zones 5 creates 5 sequential channels
    args = build_parser().parse_args(["--zones", "5"])
    cfg5 = build_config(args)
    assert len(cfg5.zones) == 5
    assert [z.channel_index for z in cfg5.zones] == [0, 1, 2, 3, 4]

    app = _make_test_app(tmp_path)
    with _auth_client(app) as client:
        devs_resp = client.get("/api/devices")
        assert devs_resp.status_code == 200
        assert "devices" in devs_resp.json()

        # Scale from 2 zones up to 5 zones across different channels & modes
        for idx, (name, ch, mode) in enumerate(
            [
                ("Front Door", 2, "contact"),
                ("Back Window", 3, "contact_tamper"),
                ("Garage USB Mic", 0, "microphone"),
            ],
            start=3,
        ):
            r = client.post(
                "/api/zones",
                json={"name": name, "channel_index": ch, "device": 99 if idx == 5 else None, "sensor_mode": mode},
            )
            assert r.status_code == 200
            body = r.json()
            assert body["zone"]["name"] == name
            assert body["zone"]["sensor_mode"] == mode
            assert len(body["status"]["zones"]) == idx

        # Delete zones down to 1, then verify last zone cannot be deleted
        all_slugs = [z["slug"] for z in client.get("/api/status").json()["zones"]]
        assert len(all_slugs) == 5
        for slug in all_slugs[1:]:
            r = client.delete(f"/api/zones/{slug}")
            assert r.status_code == 200
            assert r.json()["deleted"] is True

        r_last = client.delete(f"/api/zones/{all_slugs[0]}")
        assert r_last.status_code == 400


def test_phone_streamer_ws_and_tls_cert(tmp_path: Path):
    from audio_security.tls import ensure_local_tls_cert

    cert_path, key_path, _ips = ensure_local_tls_cert(tmp_path / "certs")
    assert cert_path.is_file() and key_path.is_file()
    # Second call should reuse cached certificate cleanly
    cert_path2, key_path2, _ = ensure_local_tls_cert(tmp_path / "certs")
    assert cert_path2 == cert_path and key_path2 == key_path

    app = _make_test_app(tmp_path)
    with _auth_client(app) as client:
        assert client.get("/phone").status_code == 200
        assert client.get("/static/phone.js").status_code == 200
        info = client.get("/api/phone-info").json()
        assert "/phone?token=" in info["primary_url"]

        with client.websocket_connect("/ws/remote-mic") as pws:
            pws.send_json(
                {
                    "type": "hello",
                    "name": "Hallway Phone",
                    "samplerate": 16000,
                    "sensor_mode": "contact",
                    "threshold_db": -20.0,
                }
            )
            ready = pws.receive_json()
            assert ready["type"] == "ready"
            slug = ready["slug"]
            assert ready["zone"]["source_type"] == "remote"

            # Verify phone appears live in /api/status alongside local zones
            zones = client.get("/api/status").json()["zones"]
            assert any(z["slug"] == slug and z["source_type"] == "remote" for z in zones)

            # Stream a loud 16 kHz PCM16 frame (-6 dBFS sine-like burst) -> triggers instant contact alert
            pcm = (np.full(1024, 0.5, dtype=np.float32) * 32767.0).astype("<i2").tobytes()
            pws.send_bytes(pcm)
            telem = pws.receive_json()
            assert telem["type"] == "telemetry"
            assert telem["zone"]["state"] == "RECORDING"
            assert telem["zone"]["peak_db"] > -10.0

        # After phone disconnects, remote zone is cleanly unregistered
        zones_after = client.get("/api/status").json()["zones"]
        assert all(z["slug"] != slug for z in zones_after)


def test_security_presets_pin_deterrence_qr_peaks_listen_and_webhook(tmp_path: Path):
    from audio_security.settings import apply_saved_settings, load_settings

    clip_name = "20261211_140512_123_zone1_peakm12.3dB.wav"
    _write_dummy_wav(tmp_path / clip_name, samplerate=16000, seconds=0.5)

    settings_file = tmp_path / "settings.json"
    cfg = MonitorConfig(recordings_dir=tmp_path, show_meter=False)
    siren = SirenController(
        config=SirenConfig(enabled=True, duration_seconds=1.5, volume=0.7, cooldown_seconds=0.1),
        player_fn=lambda _p, c: c.wait(timeout=0.05),
    )
    monitor = AudioSecurityMonitor(config=cfg, siren=siren)
    app = create_app(
        config=cfg,
        monitor=monitor,
        autostart=False,
        https_port=8443,
        settings_path=settings_file,
        api_token="test-secret-token-1234567890",
    )

    with _auth_client(app) as client:
        # QR code SVG
        qr_resp = client.get("/api/phone-qr")
        assert qr_resp.status_code == 200
        assert "svg" in qr_resp.headers["content-type"]
        assert "<svg" in qr_resp.text

        # Waveform peaks
        peaks_resp = client.get(f"/api/recordings/{clip_name}/peaks?bars=60")
        assert peaks_resp.status_code == 200
        assert len(peaks_resp.json()["peaks"]) == 60

        # Deterrence mode + Custom WAV upload
        r_det = client.post("/api/siren/config", json={"deterrence_mode": "escalate"})
        assert r_det.status_code == 200
        assert r_det.json()["deterrence_mode"] == "escalate"

        wav_bytes = (tmp_path / clip_name).read_bytes()
        r_up = client.post(
            "/api/siren/upload",
            files={"file": ("warning.wav", wav_bytes, "audio/wav")},
        )
        assert r_up.status_code == 200
        assert r_up.json()["siren"]["deterrence_mode"] == "custom_wav"
        assert r_up.json()["siren"]["has_custom_wav"] is True

        # Security PIN + Modes + Settings persistence
        r_sec_cfg = client.post(
            "/api/security/config",
            json={"pin_code": "4321", "exit_delay_seconds": 0, "entry_delay_seconds": 5, "schedule_enabled": True},
        )
        assert r_sec_cfg.status_code == 200
        assert r_sec_cfg.json()["pin_enabled"] is True

        # Wrong PIN blocked on disarm
        assert client.post("/api/security/mode", json={"mode": "DISARMED", "pin": "0000"}).status_code == 403
        # Right PIN succeeds and disarms all zones
        r_dis = client.post("/api/security/mode", json={"mode": "DISARMED", "pin": "4321"})
        assert r_dis.status_code == 200
        assert all(z["armed"] is False for z in r_dis.json()["status"]["zones"])

        # Switch back to AWAY
        r_away = client.post("/api/security/mode", json={"mode": "AWAY"})
        assert r_away.status_code == 200
        assert all(z["armed"] is True for z in r_away.json()["status"]["zones"])

        # External sensor webhook
        r_hook = client.post(
            "/api/sensors/event",
            json={"sensor": "Front Door Reed", "event": "opened", "trigger_siren": True},
        )
        assert r_hook.status_code == 200
        assert r_hook.json()["accepted"] is True

        # Notifier config (requires explicit confirm_attach_wav for outbound WAV clips)
        r_not = client.post(
            "/api/notifications/config",
            json={
                "enabled": True,
                "ntfy_url": "https://ntfy.sh/test-topic",
                "attach_wav": True,
                "confirm_attach_wav": True,
            },
        )
        assert r_not.status_code == 200
        assert r_not.json()["has_ntfy"] is True

        # Live Listen-In WebSocket
        with client.websocket_connect("/ws/listen/zone1") as lws:
            ready = lws.receive_json()
            assert ready["type"] == "listen_ready"
            assert ready["samplerate"] == 16000

    # Verify settings.json persisted and hydrates cleanly
    saved = load_settings(settings_file)
    assert saved is not None
    fresh_cfg = MonitorConfig()
    sec_loaded, not_loaded = apply_saved_settings(fresh_cfg, saved)
    assert sec_loaded.pin_code == ""
    assert sec_loaded.check_pin("4321") is True
    assert sec_loaded.entry_delay_seconds == 5
    assert not_loaded.ntfy_url == "https://ntfy.sh/test-topic"
