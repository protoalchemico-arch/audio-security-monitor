"""FastAPI + WebSocket backend for the Scarlett 2i4 Audio Security Monitor dashboard."""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import io
import json
import logging
import os
import queue
import re
import secrets
import threading
import time
import wave
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Optional
from urllib.parse import quote, urlparse

import numpy as np
import segno
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import MonitorConfig
from .console import ConsoleReporter
from .device import list_input_devices
from .dsp import float32_to_pcm16, resample_to_16k
from .engine import AudioSecurityMonitor
from .recorder import SavedClip
from .settings import save_settings
from .tls import detect_lan_ips
from .zone import ZoneEvent

STATIC_DIR = Path(__file__).resolve().parent / "static"
SESSION_COOKIE_NAME = "audio_sec_session"
_logger = logging.getLogger(__name__)

_LOGIN_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Sign In • Audio Security Monitor</title>
  <style>
    body { margin:0; min-height:100vh; display:grid; place-items:center; background:#090d14; color:#e6edf7; font-family:system-ui,sans-serif; }
    .card { width:min(380px,92vw); background:#111824; border:1px solid #233046; border-radius:12px; padding:24px; display:flex; flex-direction:column; gap:14px; }
    h1 { margin:0; font-size:1.1rem; }
    p { margin:0; font-size:0.85rem; color:#8b9bb4; }
    input { width:100%; box-sizing:border-box; padding:10px 12px; border-radius:8px; border:1px solid #334766; background:#0b1320; color:#e6edf7; font-family:monospace; }
    button { padding:10px 14px; border-radius:8px; border:1px solid #3b82f6; background:rgba(59,130,246,0.25); color:#dbeafe; font-weight:600; cursor:pointer; }
    .err { color:#f87171; font-size:0.82rem; min-height:1.1em; }
  </style>
</head>
<body>
  <form class="card" id="login-form">
    <h1>Audio Security Monitor</h1>
    <p>Enter the API access token printed in the server console to sign in.</p>
    <input type="password" id="token-input" placeholder="Access token" required autofocus autocomplete="current-password" />
    <button type="submit">Sign In</button>
    <div class="err" id="err"></div>
  </form>
  <script>
    document.getElementById("login-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const err = document.getElementById("err");
      err.textContent = "";
      const token = document.getElementById("token-input").value.trim();
      const resp = await fetch("/api/auth/login", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({token})
      });
      if (resp.ok) { location.reload(); } else { err.textContent = "Invalid access token."; }
    });
  </script>
</body>
</html>"""


class AuthLoginRequest(BaseModel):
    token: str = Field(..., min_length=1, max_length=256)


def _extract_bearer(auth_header: Optional[str]) -> Optional[str]:
    if not auth_header:
        return None
    parts = auth_header.strip().split(" ", 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip()
    return None


def _tokens_match(candidate: Optional[str], expected: str) -> bool:
    if not candidate or not expected:
        return False
    return hmac.compare_digest(candidate.encode("utf-8"), expected.encode("utf-8"))


def _check_ws_origin(ws: WebSocket) -> bool:
    """Reject cross-site WebSocket connections when an Origin header is supplied."""
    origin = ws.headers.get("origin")
    if not origin:
        return True
    host = ws.headers.get("host")
    if not host:
        return False
    try:
        parsed = urlparse(origin)
        return parsed.netloc.lower() == host.lower()
    except Exception:
        return False


def _is_ws_authenticated(ws: WebSocket, expected_token: str) -> bool:
    if not _check_ws_origin(ws):
        return False
    candidates = (
        _extract_bearer(ws.headers.get("authorization")),
        ws.headers.get("x-api-key"),
        ws.cookies.get(SESSION_COOKIE_NAME),
        ws.query_params.get("token"),
    )
    return any(_tokens_match(c, expected_token) for c in candidates)

_FILENAME_RE = re.compile(
    r"^(?P<date>\d{8})_(?P<time>\d{6})(?:_(?P<ms>\d{3}))?_"
    r"(?P<slug>[a-zA-Z0-9_-]+)_peak(?P<peak>m?\d+(?:\.\d+)?)dB(?:_\d+)?\.wav$"
)


class ThresholdUpdate(BaseModel):
    threshold_db: float = Field(..., ge=-120.0, le=0.0)


class ArmedUpdate(BaseModel):
    armed: bool


class SensorModeUpdate(BaseModel):
    sensor_mode: Literal["microphone", "contact", "contact_tamper"]


class CreateZoneRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=64)
    channel_index: int = Field(default=0, ge=0, le=63)
    device: Optional[int | str] = None
    sensor_mode: Literal["microphone", "contact", "contact_tamper"] = "microphone"
    threshold_db: float = Field(default=-35.0, ge=-120.0, le=0.0)
    armed: bool = True


class SirenConfigUpdate(BaseModel):
    enabled: Optional[bool] = None
    duration_seconds: Optional[float] = Field(default=None, ge=0.5, le=60.0)
    volume: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    cooldown_seconds: Optional[float] = Field(default=None, ge=0.0, le=60.0)
    deterrence_mode: Optional[Literal["siren", "warning_chime", "escalate", "custom_wav"]] = None


class SmartFilterUpdate(BaseModel):
    enabled: Optional[bool] = None
    highpass_enabled: Optional[bool] = None
    highpass_hz: Optional[float] = Field(default=None, ge=0.0, le=1000.0)
    adaptive_floor_enabled: Optional[bool] = None
    min_snr_db: Optional[float] = Field(default=None, ge=0.0, le=40.0)
    min_confidence: Optional[float] = Field(default=None, ge=0.05, le=0.95)
    discard_ignored_clips: Optional[bool] = None
    allow_glass_break: Optional[bool] = None
    allow_voices: Optional[bool] = None
    allow_doors_footsteps: Optional[bool] = None
    allow_unclassified: Optional[bool] = None
    custom_ignore_threshold: Optional[float] = Field(default=None, ge=0.5, le=0.98)


class IgnoreSoundRequest(BaseModel):
    event_id: str = Field(..., min_length=1, max_length=64)
    label: Optional[str] = Field(default=None, max_length=64)


class SecurityModeRequest(BaseModel):
    mode: Literal["AWAY", "NIGHT", "DISARMED"]
    pin: str = ""


class SecurityConfigUpdate(BaseModel):
    exit_delay_seconds: Optional[int] = Field(default=None, ge=0, le=120)
    entry_delay_seconds: Optional[int] = Field(default=None, ge=0, le=120)
    pin_code: Optional[str] = Field(default=None, max_length=64)
    current_pin: Optional[str] = Field(default=None, max_length=64)
    schedule_enabled: Optional[bool] = None
    schedule_arm_time: Optional[str] = None
    schedule_disarm_time: Optional[str] = None
    schedule_mode: Optional[Literal["AWAY", "NIGHT"]] = None


class NotifierConfigUpdate(BaseModel):
    enabled: Optional[bool] = None
    ntfy_url: Optional[str] = None
    telegram_bot_token: Optional[str] = None
    telegram_chat_id: Optional[str] = None
    discord_webhook_url: Optional[str] = None
    attach_wav: Optional[bool] = None
    confirm_attach_wav: bool = False


class ExternalSensorEvent(BaseModel):
    sensor: str = Field(..., min_length=1, max_length=64)
    event: str = Field(default="triggered", min_length=1, max_length=128)
    trigger_siren: bool = True


class _ConnectionHub:
    """Tracks active WebSocket clients and broadcasts JSON payloads safely."""

    def __init__(self) -> None:
        self._clients: set[WebSocket] = set()
        self._lock = asyncio.Lock()

    async def add(self, ws: WebSocket) -> None:
        async with self._lock:
            self._clients.add(ws)

    async def remove(self, ws: WebSocket) -> None:
        async with self._lock:
            self._clients.discard(ws)

    async def count(self) -> int:
        async with self._lock:
            return len(self._clients)

    async def broadcast(self, payload: dict[str, Any]) -> None:
        async with self._lock:
            clients = list(self._clients)
        if not clients:
            return
        stale: list[WebSocket] = []
        for ws in clients:
            try:
                await ws.send_json(payload)
            except Exception:
                stale.append(ws)
        if stale:
            async with self._lock:
                for ws in stale:
                    self._clients.discard(ws)


def _validate_recording_filename(recordings_dir: Path, filename: str) -> Path:
    if not filename or "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid recording filename.")
    if not filename.lower().endswith(".wav"):
        raise HTTPException(status_code=400, detail="Only WAV recordings are supported.")
    base = recordings_dir.resolve()
    target = (base / filename).resolve()
    if target.parent != base:
        raise HTTPException(status_code=400, detail="Invalid recording path.")
    return target


def _zone_name_for_slug(slug: str, zone_names: dict[str, str]) -> str:
    if slug in zone_names:
        return zone_names[slug]
    match = re.match(r"^zone(\d+)$", slug, re.IGNORECASE)
    if match:
        return f"Zone {match.group(1)}"
    return slug.replace("_", " ").replace("-", " ").title()


def _parse_recording_file(path: Path, zone_names: dict[str, str]) -> dict[str, Any]:
    stat = path.stat()
    filename = path.name
    zone_slug = "zone1"
    peak_db: Optional[float] = None
    timestamp_iso = datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="milliseconds")

    match = _FILENAME_RE.match(filename)
    if match:
        zone_slug = match.group("slug")
        raw_peak = match.group("peak")
        try:
            peak_db = float(raw_peak.replace("m", "-"))
        except ValueError:
            peak_db = None
        try:
            ms = int(match.group("ms") or "0")
            dt = datetime.strptime(
                f"{match.group('date')}_{match.group('time')}",
                "%Y%m%d_%H%M%S",
            ).replace(microsecond=ms * 1000)
            timestamp_iso = dt.isoformat(timespec="milliseconds")
        except ValueError:
            pass

    duration_seconds = 0.0
    try:
        with wave.open(str(path), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            if rate > 0:
                duration_seconds = frames / float(rate)
    except Exception:
        duration_seconds = 0.0

    encoded = quote(filename, safe="")
    return {
        "filename": filename,
        "zone_slug": zone_slug,
        "zone_name": _zone_name_for_slug(zone_slug, zone_names),
        "timestamp": timestamp_iso,
        "duration_seconds": round(duration_seconds, 2),
        "peak_db": round(peak_db, 1) if peak_db is not None else None,
        "size_bytes": stat.st_size,
        "play_url": f"/api/recordings/{encoded}",
        "download_url": f"/api/recordings/{encoded}?download=1",
    }


def _recording_from_saved_clip(saved: SavedClip) -> dict[str, Any]:
    path = saved.path
    clip = saved.clip
    filename = path.name
    size_bytes = path.stat().st_size if path.exists() else 0
    encoded = quote(filename, safe="")
    return {
        "filename": filename,
        "zone_slug": clip.zone_slug,
        "zone_name": clip.zone_name,
        "timestamp": clip.triggered_at.isoformat(timespec="milliseconds"),
        "duration_seconds": round(clip.duration_seconds, 2),
        "peak_db": round(clip.peak_db, 1),
        "size_bytes": size_bytes,
        "play_url": f"/api/recordings/{encoded}",
        "download_url": f"/api/recordings/{encoded}?download=1",
    }


def list_recordings(recordings_dir: Path, zone_names: dict[str, str]) -> list[dict[str, Any]]:
    """Scan recordings_dir and return WAV metadata sorted newest first."""
    if not recordings_dir.exists():
        return []
    wav_files = sorted(
        (p for p in recordings_dir.iterdir() if p.is_file() and p.suffix.lower() == ".wav"),
        key=lambda p: (p.stat().st_mtime, p.name),
        reverse=True,
    )
    return [_parse_recording_file(p, zone_names) for p in wav_files]


def _compute_wav_peaks(path: Path, bars: int = 120) -> tuple[list[float], float]:
    """Compute normalized peak amplitude bars in [0.0, 1.0] for waveform rendering."""
    with wave.open(str(path), "rb") as wf:
        n_frames = wf.getnframes()
        n_ch = wf.getnchannels()
        sr = wf.getframerate()
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(n_frames)
    duration = (n_frames / float(sr)) if sr > 0 else 0.0
    if not raw or sampwidth != 2:
        return [0.0] * bars, round(duration, 2)
    arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if n_ch > 1:
        arr = arr.reshape(-1, n_ch).mean(axis=1)
    if arr.size == 0:
        return [0.0] * bars, round(duration, 2)
    splits = np.array_split(np.abs(arr), bars)
    peaks = [round(float(np.max(chunk)) if chunk.size > 0 else 0.0, 3) for chunk in splits]
    return peaks, round(duration, 2)


def create_app(
    config: Optional[MonitorConfig] = None,
    *,
    monitor: Optional[AudioSecurityMonitor] = None,
    autostart: bool = True,
    telemetry_hz: float = 20.0,
    https_port: Optional[int] = None,
    http_port: int = 8080,
    settings_path: Optional[Path] = None,
    api_token: Optional[str] = None,
) -> FastAPI:
    """Create the FastAPI web application wired to an AudioSecurityMonitor."""
    resolved_token = (
        api_token
        if api_token is not None and api_token.strip()
        else (os.environ.get("AUDIO_SECURITY_TOKEN", "").strip() or secrets.token_urlsafe(32))
    )
    cfg = config or MonitorConfig(show_meter=False)
    zone_names = {z.slug: z.name for z in cfg.zones}
    hub = _ConnectionHub()
    alerts_lock = threading.Lock()
    recent_alerts: deque[dict[str, Any]] = deque(maxlen=100)
    loop_holder: dict[str, Optional[asyncio.AbstractEventLoop]] = {"loop": None}

    def schedule_broadcast(payload: dict[str, Any]) -> None:
        loop = loop_holder["loop"]
        if loop is None or loop.is_closed():
            return
        try:
            loop.call_soon_threadsafe(lambda: asyncio.create_task(hub.broadcast(payload)))
        except RuntimeError:
            pass

    def handle_zone_event(event: ZoneEvent) -> None:
        if event.kind not in ("ALERT", "IGNORED"):
            return
        entry_type = "alert" if event.kind == "ALERT" else "ignored"
        entry = {"type": entry_type, **event.to_dict()}
        with alerts_lock:
            recent_alerts.appendleft(entry)
        schedule_broadcast(entry)

    def handle_clip_saved(saved: SavedClip) -> None:
        rec = _recording_from_saved_clip(saved)
        saved_entry = {
            "type": "saved",
            "zone_slug": saved.clip.zone_slug,
            "zone_name": saved.clip.zone_name,
            "input_number": saved.clip.channel_index + 1,
            "timestamp": rec["timestamp"],
            "filename": rec["filename"],
            "duration_seconds": rec["duration_seconds"],
            "peak_db": rec["peak_db"],
        }
        with alerts_lock:
            recent_alerts.appendleft(saved_entry)
        schedule_broadcast({"type": "clip_saved", "recording": rec})

    def handle_siren_change(snapshot: dict[str, Any]) -> None:
        schedule_broadcast({"type": "siren_updated", "siren": snapshot})

    def handle_smart_filter_change(snapshot: dict[str, Any]) -> None:
        schedule_broadcast({"type": "smart_filter_updated", "smart_filter": snapshot})

    if monitor is None:
        reporter = ConsoleReporter(show_meter=False)
        monitor = AudioSecurityMonitor(
            config=cfg,
            reporter=reporter,
            on_event=handle_zone_event,
            on_saved=handle_clip_saved,
            on_siren_change=handle_siren_change,
            on_smart_filter_change=handle_smart_filter_change,
        )
    else:
        zone_names = {z.config.slug: z.config.name for z in monitor.zones}
        cfg = monitor.config

    telemetry_interval = 1.0 / max(1.0, float(telemetry_hz))

    def persist_all() -> None:
        if settings_path is None:
            return
        try:
            zones_payload = [
                {
                    "name": zm.config.name,
                    "slug": zm.config.slug,
                    "channel_index": zm.config.channel_index,
                    "device": zm.config.device,
                    "source_type": zm.config.source_type,
                    "threshold_db": zm.threshold_db,
                    "armed": zm.armed,
                    "sensor_mode": zm.sensor_mode,
                }
                for zm in monitor.zones
            ]
            save_settings(
                settings_path,
                zones=zones_payload,
                siren=monitor.siren.snapshot(),
                smart_filter=monitor.classifier.snapshot(),
                security=monitor.security.to_storage_dict(),
                notifier=monitor.notifier.get_config().to_storage_dict(),
            )
        except Exception as exc:
            _logger.warning("Failed to persist settings to %s: %s", settings_path, exc)

    async def telemetry_loop() -> None:
        while True:
            await asyncio.sleep(telemetry_interval)
            monitor._tick_security_timers()
            if await hub.count() > 0:
                await hub.broadcast({"type": "telemetry", **monitor.get_status()})

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI):
        loop_holder["loop"] = asyncio.get_running_loop()
        if autostart:
            monitor.start_background()
        telemetry_task = asyncio.create_task(telemetry_loop())
        try:
            yield
        finally:
            telemetry_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await telemetry_task
            if autostart:
                monitor.stop_background()
            loop_holder["loop"] = None

    app = FastAPI(title="Audio Security Monitor", lifespan=lifespan)
    app.state.monitor = monitor
    app.state.hub = hub
    app.state.recent_alerts = recent_alerts
    app.state.api_token = resolved_token

    @app.middleware("http")
    async def auth_and_cache_middleware(request: Request, call_next):
        path = request.url.path
        set_session_cookie = False

        # Only POST /api/auth/login is reachable without prior authentication
        if not (path == "/api/auth/login" and request.method == "POST"):
            header_token = _extract_bearer(request.headers.get("authorization"))
            api_key = request.headers.get("x-api-key")
            cookie_token = request.cookies.get(SESSION_COOKIE_NAME)
            query_token = request.query_params.get("token") if path in ("/", "/phone") else None

            authed = (
                _tokens_match(header_token, resolved_token)
                or _tokens_match(api_key, resolved_token)
                or _tokens_match(cookie_token, resolved_token)
            )
            if not authed and _tokens_match(query_token, resolved_token):
                authed = True
                set_session_cookie = True

            if not authed:
                accept = request.headers.get("accept", "")
                if path in ("/", "/phone") and "text/html" in accept.lower():
                    return HTMLResponse(
                        content=_LOGIN_HTML,
                        status_code=401,
                        headers={"Cache-Control": "no-store"},
                    )
                return JSONResponse(
                    status_code=401,
                    content={"detail": "Authentication required."},
                    headers={"WWW-Authenticate": "Bearer"},
                )

        response = await call_next(request)
        if set_session_cookie:
            response.set_cookie(
                key=SESSION_COOKIE_NAME,
                value=resolved_token,
                httponly=True,
                samesite="strict",
                secure=(request.url.scheme == "https"),
                path="/",
            )
        if path in ("/", "/phone") or path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache, must-revalidate"
        return response

    @app.post("/api/auth/login")
    async def auth_login(request: Request, body: AuthLoginRequest) -> Response:
        if not _tokens_match(body.token.strip(), resolved_token):
            raise HTTPException(status_code=401, detail="Invalid access token.")
        resp = JSONResponse({"authenticated": True})
        resp.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=resolved_token,
            httponly=True,
            samesite="strict",
            secure=(request.url.scheme == "https"),
            path="/",
        )
        return resp

    @app.post("/api/auth/logout")
    async def auth_logout() -> Response:
        resp = JSONResponse({"authenticated": False})
        resp.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
        return resp

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        index_path = STATIC_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Dashboard UI not found.")
        return FileResponse(index_path)

    @app.get("/phone", include_in_schema=False)
    async def phone_page() -> FileResponse:
        phone_path = STATIC_DIR / "phone.html"
        if not phone_path.exists():
            raise HTTPException(status_code=404, detail="Phone streamer UI not found.")
        return FileResponse(phone_path)

    @app.get("/api/phone-info")
    async def get_phone_info() -> dict[str, Any]:
        lan_ips = detect_lan_ips()
        urls: list[str] = []
        tok_q = f"?token={quote(resolved_token, safe='')}"
        if https_port is not None:
            for ip in lan_ips:
                urls.append(f"https://{ip}:{https_port}/phone{tok_q}")
            if not urls:
                urls.append(f"https://127.0.0.1:{https_port}/phone{tok_q}")
        else:
            urls.append(f"http://127.0.0.1:{http_port}/phone{tok_q}")
        return {
            "https_enabled": https_port is not None,
            "https_port": https_port,
            "lan_ips": lan_ips if https_port is not None else [],
            "phone_urls": urls,
            "primary_url": urls[0],
        }

    @app.get("/api/phone-qr")
    async def get_phone_qr() -> Response:
        info = await get_phone_info()
        qr = segno.make(info["primary_url"], error="m")
        buf = io.BytesIO()
        qr.save(buf, kind="svg", scale=5, border=2, dark="#e6edf7", light="#0b1320")
        return Response(content=buf.getvalue(), media_type="image/svg+xml")

    @app.get("/api/status")
    async def get_status() -> dict[str, Any]:
        return monitor.get_status()

    @app.get("/api/devices")
    async def get_devices() -> dict[str, Any]:
        devs = await asyncio.to_thread(list_input_devices)
        return {
            "devices": [
                {
                    "index": d.index,
                    "name": d.name,
                    "hostapi": d.hostapi,
                    "max_input_channels": d.max_input_channels,
                    "default_samplerate": d.default_samplerate,
                }
                for d in devs
            ]
        }

    async def _restart_monitor_if_active() -> dict[str, Any]:
        if autostart or monitor.running:
            await asyncio.to_thread(monitor.stop_background, 5.0)
            monitor.start_background()
            for _ in range(25):
                if monitor.running or monitor.last_error:
                    break
                await asyncio.sleep(0.05)
        return monitor.get_status()

    @app.post("/api/zones")
    async def create_zone(body: CreateZoneRequest) -> dict[str, Any]:
        try:
            created = monitor.add_zone(
                name=body.name,
                channel_index=body.channel_index,
                device=body.device,
                threshold_db=body.threshold_db,
                sensor_mode=body.sensor_mode,
                armed=body.armed,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        zone_names[created["slug"]] = created["name"]
        persist_all()
        status = await _restart_monitor_if_active()
        await hub.broadcast({"type": "status", **status})
        return {"zone": created, "status": status}

    @app.delete("/api/zones/{slug}")
    async def delete_zone(slug: str) -> dict[str, Any]:
        try:
            monitor.remove_zone(slug)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        persist_all()
        status = await _restart_monitor_if_active()
        await hub.broadcast({"type": "status", **status})
        return {"deleted": True, "slug": slug, "status": status}

    @app.post("/api/zones/{slug}/threshold")
    async def update_zone_threshold(slug: str, body: ThresholdUpdate) -> dict[str, Any]:
        try:
            updated = monitor.set_zone_threshold(slug, body.threshold_db)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        persist_all()
        await hub.broadcast({"type": "zones_updated", "zones": monitor.get_zones_snapshot()})
        return updated

    @app.post("/api/zones/{slug}/armed")
    async def update_zone_armed(slug: str, body: ArmedUpdate) -> dict[str, Any]:
        try:
            updated = monitor.set_zone_armed(slug, body.armed)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        persist_all()
        await hub.broadcast({"type": "zones_updated", "zones": monitor.get_zones_snapshot()})
        return updated

    @app.post("/api/zones/{slug}/mode")
    async def update_zone_sensor_mode(slug: str, body: SensorModeUpdate) -> dict[str, Any]:
        try:
            updated = monitor.set_zone_sensor_mode(slug, body.sensor_mode)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        persist_all()
        await hub.broadcast({"type": "zones_updated", "zones": monitor.get_zones_snapshot()})
        return updated

    @app.post("/api/zones/{slug}/reset-floor")
    async def reset_zone_floor(slug: str) -> dict[str, Any]:
        try:
            updated = monitor.reset_zone_ambient_floor(slug)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        await hub.broadcast({"type": "zones_updated", "zones": monitor.get_zones_snapshot()})
        return updated

    @app.post("/api/siren/config")
    async def update_siren_config(body: SirenConfigUpdate) -> dict[str, Any]:
        snapshot = monitor.siren.update_config(
            enabled=body.enabled,
            duration_seconds=body.duration_seconds,
            volume=body.volume,
            cooldown_seconds=body.cooldown_seconds,
            deterrence_mode=body.deterrence_mode,
        )
        persist_all()
        await hub.broadcast({"type": "siren_updated", "siren": snapshot})
        return snapshot

    @app.post("/api/siren/upload")
    async def upload_custom_alarm(file: UploadFile = File(...)) -> dict[str, Any]:
        raw = await file.read()
        if not raw or len(raw) > 20 * 1024 * 1024:
            raise HTTPException(status_code=400, detail="WAV file must be non-empty and under 20 MB.")
        try:
            with wave.open(io.BytesIO(raw), "rb") as wf:
                if wf.getsampwidth() != 2 or wf.getnframes() <= 0:
                    raise ValueError("Only 16-bit PCM WAV files are supported.")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid WAV file: {exc}") from exc

        alarm_path = cfg.recordings_dir.resolve().parent / "custom_alarm.wav"
        alarm_path.parent.mkdir(parents=True, exist_ok=True)
        alarm_path.write_bytes(raw)
        snapshot = monitor.siren.update_config(
            custom_wav_path=str(alarm_path),
            deterrence_mode="custom_wav",
        )
        persist_all()
        await hub.broadcast({"type": "siren_updated", "siren": snapshot})
        return {"uploaded": True, "siren": snapshot}

    @app.post("/api/siren/test")
    async def test_siren() -> dict[str, Any]:
        started = monitor.siren.test()
        snapshot = monitor.siren.snapshot()
        if not started and not snapshot.get("playing"):
            raise HTTPException(
                status_code=429,
                detail="Siren test rate limit exceeded. Wait before testing again.",
            )
        await hub.broadcast({"type": "siren_updated", "siren": snapshot})
        return {"started": started, "siren": snapshot}

    @app.post("/api/siren/stop")
    async def stop_siren() -> dict[str, Any]:
        stopped = monitor.siren.stop()
        snapshot = monitor.siren.snapshot()
        await hub.broadcast({"type": "siren_updated", "siren": snapshot})
        return {"stopped": stopped, "siren": snapshot}

    @app.post("/api/smart-filter/config")
    async def update_smart_filter_config(body: SmartFilterUpdate) -> dict[str, Any]:
        updates = body.model_dump(exclude_none=True)
        snapshot = monitor.update_smart_filter(**updates)
        persist_all()
        await hub.broadcast({"type": "smart_filter_updated", "smart_filter": snapshot})
        return snapshot

    @app.post("/api/smart-filter/ignore-sound")
    async def learn_ignore_sound(body: IgnoreSoundRequest) -> dict[str, Any]:
        try:
            entry = monitor.classifier.learn_ignore_from_event(body.event_id, label=body.label)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        snapshot = monitor.classifier.snapshot()
        await hub.broadcast({"type": "smart_filter_updated", "smart_filter": snapshot})
        return {"learned": entry, "smart_filter": snapshot}

    @app.delete("/api/smart-filter/ignored-sounds/{sound_id}")
    async def remove_ignored_sound(sound_id: str) -> dict[str, Any]:
        removed = monitor.classifier.delete_ignored_sound(sound_id)
        if not removed:
            raise HTTPException(status_code=404, detail="Learned sound not found.")
        snapshot = monitor.classifier.snapshot()
        await hub.broadcast({"type": "smart_filter_updated", "smart_filter": snapshot})
        return {"deleted": True, "smart_filter": snapshot}

    @app.post("/api/security/mode")
    async def set_security_mode(body: SecurityModeRequest) -> dict[str, Any]:
        try:
            sec = monitor.set_security_mode(body.mode, pin=body.pin)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        persist_all()
        status = monitor.get_status()
        await hub.broadcast({"type": "status", **status})
        return {"security": sec, "status": status}

    @app.post("/api/security/config")
    async def update_security_config(body: SecurityConfigUpdate) -> dict[str, Any]:
        try:
            sec = monitor.update_security_config(**body.model_dump(exclude_none=True))
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        persist_all()
        status = monitor.get_status()
        await hub.broadcast({"type": "status", **status})
        return sec

    @app.post("/api/notifications/config")
    async def update_notifications_config(body: NotifierConfigUpdate) -> dict[str, Any]:
        try:
            snap = monitor.notifier.update_config(**body.model_dump(exclude_none=True))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        persist_all()
        await hub.broadcast({"type": "notifier_updated", "notifier": snap})
        return snap

    @app.post("/api/notifications/test")
    async def test_notifications() -> dict[str, Any]:
        ok, message = await asyncio.to_thread(monitor.notifier.send_test)
        snap = monitor.notifier.snapshot(mask_secrets=True)
        await hub.broadcast({"type": "notifier_updated", "notifier": snap})
        return {"ok": ok, "message": message, "notifier": snap}

    @app.post("/api/sensors/event")
    async def receive_external_sensor(body: ExternalSensorEvent) -> dict[str, Any]:
        now = datetime.now()
        entry = {
            "type": "alert",
            "kind": "ALERT",
            "zone_name": body.sensor,
            "zone_slug": "external_sensor",
            "channel_index": -1,
            "input_number": 0,
            "timestamp": now.isoformat(timespec="milliseconds"),
            "rms_db": 0.0,
            "peak_db": 0.0,
            "threshold_db": 0.0,
            "reason": "external_sensor",
            "classification_label": body.event,
            "classification_category": "external_sensor",
            "classification_confidence": 1.0,
            "top_classes": [],
            "event_id": "",
        }
        with alerts_lock:
            recent_alerts.appendleft(entry)
        await hub.broadcast(entry)
        monitor.notifier.notify_alert(
            title=f"Sensor Alert — {body.sensor}",
            message=f"External sensor event: {body.event}",
        )
        siren_triggered = False
        if body.trigger_siren and monitor.security.mode != "DISARMED":
            monitor._trigger_alarm_with_entry_delay(f"sensor:{body.sensor}")
            siren_triggered = True
        return {"accepted": True, "siren_triggered": siren_triggered}

    @app.get("/api/recordings/{filename}/peaks")
    async def get_recording_peaks(filename: str, bars: int = Query(default=120, ge=20, le=400)) -> dict[str, Any]:
        target = _validate_recording_filename(cfg.recordings_dir, filename)
        if not target.is_file():
            raise HTTPException(status_code=404, detail="Recording not found.")
        peaks, duration = await asyncio.to_thread(_compute_wav_peaks, target, bars)
        return {"filename": target.name, "peaks": peaks, "duration_seconds": duration}

    @app.get("/api/recordings")
    async def get_recordings() -> dict[str, Any]:
        recs = list_recordings(cfg.recordings_dir, zone_names)
        with alerts_lock:
            alerts_copy = list(recent_alerts)
        return {"recordings": recs, "alerts": alerts_copy}

    @app.get("/api/recordings/{filename}")
    async def get_recording_file(
        filename: str,
        download: bool = Query(default=False),
    ) -> FileResponse:
        target = _validate_recording_filename(cfg.recordings_dir, filename)
        if not target.is_file():
            raise HTTPException(status_code=404, detail="Recording not found.")
        if download:
            return FileResponse(target, media_type="audio/wav", filename=target.name)
        return FileResponse(target, media_type="audio/wav")

    @app.delete("/api/recordings/{filename}")
    async def delete_recording(filename: str) -> dict[str, Any]:
        target = _validate_recording_filename(cfg.recordings_dir, filename)
        if not target.is_file():
            raise HTTPException(status_code=404, detail="Recording not found.")
        try:
            target.unlink()
        except OSError as exc:
            raise HTTPException(status_code=500, detail=f"Failed to delete recording: {exc}") from exc
        await hub.broadcast({"type": "clip_deleted", "filename": target.name})
        return {"deleted": True, "filename": target.name}

    @app.post("/api/reconnect")
    async def reconnect_audio() -> dict[str, Any]:
        await asyncio.to_thread(monitor.stop_background, 5.0)
        monitor.start_background()
        # Give PortAudio a brief moment to either start streaming or record an error
        for _ in range(20):
            if monitor.running or monitor.last_error:
                break
            await asyncio.sleep(0.05)
        status = monitor.get_status()
        await hub.broadcast({"type": "status", **status})
        return status

    @app.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket) -> None:
        if not _is_ws_authenticated(ws, resolved_token):
            await ws.close(code=1008)
            return
        await ws.accept()
        await hub.add(ws)
        try:
            with alerts_lock:
                alerts_copy = list(recent_alerts)
            await ws.send_json(
                {
                    "type": "init",
                    "status": monitor.get_status(),
                    "recordings": list_recordings(cfg.recordings_dir, zone_names),
                    "alerts": alerts_copy,
                }
            )
            while True:
                msg = await ws.receive_json()
                if not isinstance(msg, dict):
                    continue
                msg_type = msg.get("type")
                if msg_type == "set_threshold":
                    slug = str(msg.get("slug", ""))
                    raw_db = msg.get("threshold_db")
                    if slug and raw_db is not None:
                        try:
                            monitor.set_zone_threshold(slug, float(raw_db))
                            await hub.broadcast(
                                {"type": "zones_updated", "zones": monitor.get_zones_snapshot()}
                            )
                        except (KeyError, ValueError, TypeError):
                            pass
                elif msg_type == "set_armed":
                    slug = str(msg.get("slug", ""))
                    if slug and "armed" in msg:
                        try:
                            monitor.set_zone_armed(slug, bool(msg["armed"]))
                            await hub.broadcast(
                                {"type": "zones_updated", "zones": monitor.get_zones_snapshot()}
                            )
                        except KeyError:
                            pass
                elif msg_type == "set_sensor_mode":
                    slug = str(msg.get("slug", ""))
                    mode = str(msg.get("sensor_mode", ""))
                    if slug and mode:
                        try:
                            monitor.set_zone_sensor_mode(slug, mode)
                            await hub.broadcast(
                                {"type": "zones_updated", "zones": monitor.get_zones_snapshot()}
                            )
                        except (KeyError, ValueError):
                            pass
                elif msg_type == "set_siren_config":
                    try:
                        snapshot = monitor.siren.update_config(
                            enabled=msg.get("enabled"),
                            duration_seconds=msg.get("duration_seconds"),
                            volume=msg.get("volume"),
                            cooldown_seconds=msg.get("cooldown_seconds"),
                        )
                        await hub.broadcast({"type": "siren_updated", "siren": snapshot})
                    except (ValueError, TypeError):
                        pass
                elif msg_type == "set_smart_filter_config":
                    try:
                        validated = SmartFilterUpdate(**{k: v for k, v in msg.items() if k != "type"})
                        updates = validated.model_dump(exclude_none=True)
                        if updates:
                            snapshot = monitor.update_smart_filter(**updates)
                            await hub.broadcast(
                                {"type": "smart_filter_updated", "smart_filter": snapshot}
                            )
                    except Exception:
                        pass
        except WebSocketDisconnect:
            pass
        finally:
            await hub.remove(ws)

    @app.websocket("/ws/remote-mic")
    async def remote_mic_websocket(ws: WebSocket) -> None:
        if not _is_ws_authenticated(ws, resolved_token):
            await ws.close(code=1008)
            return
        await ws.accept()
        registered_slug: Optional[str] = None
        last_feedback = 0.0
        try:
            hello = await ws.receive_json()
            if not isinstance(hello, dict) or hello.get("type") != "hello":
                await ws.close(code=1008)
                return

            try:
                name = str(hello.get("name") or "Phone Mic").strip()[:48] or "Phone Mic"
                samplerate = int(hello.get("samplerate") or 16000)
                sensor_mode = str(hello.get("sensor_mode") or "microphone")
                if sensor_mode not in ("microphone", "contact", "contact_tamper"):
                    sensor_mode = "microphone"
                raw_thresh = hello.get("threshold_db")
                threshold_db = max(-120.0, min(0.0, float(raw_thresh))) if raw_thresh is not None else -35.0
                client_host = ws.client.host if ws.client else "Wi-Fi"

                zone_snap = monitor.register_remote_zone(
                    name=name,
                    samplerate=samplerate,
                    sensor_mode=sensor_mode,
                    threshold_db=threshold_db,
                    device_label=f"Phone ({client_host})",
                )
            except (ValueError, TypeError):
                await ws.close(code=1008)
                return

            registered_slug = zone_snap["slug"]
            zone_names[registered_slug] = zone_snap["name"]

            await ws.send_json({"type": "ready", "slug": registered_slug, "zone": zone_snap})
            await hub.broadcast({"type": "status", **monitor.get_status()})

            while True:
                packet = await ws.receive()
                if packet.get("type") == "websocket.disconnect":
                    break

                raw_bytes = packet.get("bytes")
                if raw_bytes is not None:
                    # Reject oversized binary payloads (>64 KiB = 32768 PCM16 samples)
                    if len(raw_bytes) > 65536:
                        await ws.close(code=1009)
                        break
                    # Decode little-endian 16-bit PCM mono samples into float32 [-1, 1]
                    usable = len(raw_bytes) - (len(raw_bytes) % 2)
                    if usable <= 0:
                        continue
                    pcm = np.frombuffer(raw_bytes[:usable], dtype="<i2")
                    samples = pcm.astype(np.float32) / 32768.0
                    snap = await asyncio.to_thread(monitor.feed_remote_audio, registered_slug, samples)
                    if snap is None:
                        await ws.send_json({"type": "removed"})
                        break
                    now = time.monotonic()
                    if (now - last_feedback) >= 0.2:
                        last_feedback = now
                        await ws.send_json({"type": "telemetry", "zone": snap})
                    continue

                raw_text = packet.get("text")
                if raw_text:
                    try:
                        msg = json.loads(raw_text)
                    except Exception:
                        continue
                    if not isinstance(msg, dict):
                        continue
                    mtype = msg.get("type")
                    if mtype == "stop":
                        break
                    if mtype == "set_sensor_mode" and msg.get("sensor_mode"):
                        try:
                            monitor.set_zone_sensor_mode(registered_slug, str(msg["sensor_mode"]))
                            await hub.broadcast({"type": "zones_updated", "zones": monitor.get_zones_snapshot()})
                        except (KeyError, ValueError):
                            pass
        except WebSocketDisconnect:
            pass
        finally:
            if registered_slug is not None:
                monitor.unregister_remote_zone(registered_slug)
                await hub.broadcast({"type": "status", **monitor.get_status()})

    @app.websocket("/ws/listen/{slug}")
    async def listen_zone_websocket(ws: WebSocket, slug: str) -> None:
        if not _is_ws_authenticated(ws, resolved_token):
            await ws.close(code=1008)
            return
        await ws.accept()
        try:
            sub_id, audio_q = monitor.subscribe_listen(slug)
        except (KeyError, RuntimeError):
            await ws.close(code=1008)
            return
        try:
            await ws.send_json({"type": "listen_ready", "slug": slug, "samplerate": 16000})
            while True:
                try:
                    raw_samples, orig_sr = await asyncio.to_thread(audio_q.get, True, 0.25)
                    wav16 = await asyncio.to_thread(resample_to_16k, raw_samples, orig_sr)
                    if wav16.size > 0:
                        await ws.send_bytes(float32_to_pcm16(wav16))
                except queue.Empty:
                    if ws.client_state.name != "CONNECTED":
                        break
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            monitor.unsubscribe_listen(slug, sub_id)

    return app
