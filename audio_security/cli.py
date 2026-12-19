"""Command-line interface for launching the Audio Security Monitor (Web GUI or CLI)."""

from __future__ import annotations

import argparse
import signal
import sys
from pathlib import Path
from typing import Optional, Sequence

from .config import VALID_SENSOR_MODES, MonitorConfig, SmartFilterConfig, ZoneConfig
from .device import list_input_devices, resolve_input_device
from .engine import AudioSecurityMonitor
from .siren import SirenConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="audio-security",
        description="Offline AI-powered multi-zone audio security monitor.",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List available PortAudio input devices and exit.",
    )
    parser.add_argument(
        "--cli",
        action="store_true",
        help="Run in terminal-only CLI mode instead of starting the web dashboard.",
    )

    # Web server options
    web_group = parser.add_argument_group("Web Dashboard")
    web_group.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host address for the web dashboard (default: 127.0.0.1).",
    )
    web_group.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Port for the web dashboard (default: 8080).",
    )
    web_group.add_argument(
        "--api-token",
        default=None,
        help="API access token required for all dashboard/API/WebSocket requests (or set AUDIO_SECURITY_TOKEN; auto-generated if omitted).",
    )
    web_group.add_argument(
        "--enable-lan-https",
        action="store_true",
        help="Explicitly bind the companion HTTPS listener on 0.0.0.0 for LAN mobile /phone streaming (disabled by default; loopback-only unless set).",
    )
    web_group.add_argument(
        "--https-port",
        type=int,
        default=8443,
        help="Companion LAN HTTPS port when --enable-lan-https is enabled (default: 8443).",
    )
    web_group.add_argument(
        "--certs-dir",
        type=Path,
        default=Path("certs"),
        help="Directory for auto-generated self-signed local LAN TLS certs (default: ./certs).",
    )
    web_group.add_argument(
        "--settings-file",
        type=Path,
        default=Path("settings.json"),
        help="Path to persistent JSON settings file (default: ./settings.json).",
    )
    web_group.add_argument(
        "--no-load-settings",
        action="store_true",
        help="Start fresh with CLI flags instead of loading saved settings.json.",
    )

    # Audio capture options
    audio_group = parser.add_argument_group("Audio Capture")
    audio_group.add_argument(
        "-d",
        "--device",
        default=None,
        help="PortAudio input device index or name substring (auto-detects Scarlett 2i4 by default).",
    )
    audio_group.add_argument(
        "--samplerate",
        type=int,
        default=48000,
        help="Capture sample rate in Hz (default: 48000).",
    )
    audio_group.add_argument(
        "--blocksize",
        type=int,
        default=1024,
        help="Audio callback block size in frames (default: 1024).",
    )
    audio_group.add_argument(
        "--recordings-dir",
        type=Path,
        default=Path("recordings"),
        help="Directory where triggered WAV clips are saved (default: ./recordings).",
    )

    # Zone options
    zone_group = parser.add_argument_group("Monitoring Zones")
    zone_group.add_argument(
        "--zones",
        type=int,
        default=2,
        help="Number of sequential input channels/zones to open on the primary device (default: 2; e.g. --zones 5 for a 5+ input card).",
    )
    zone_group.add_argument(
        "--threshold",
        type=float,
        default=-35.0,
        help="Default RMS trigger threshold in dBFS for both zones (default: -35.0).",
    )
    zone_group.add_argument(
        "--zone1-name",
        default="Zone 1",
        help="Display name for Zone 1 / Input 1 (default: Zone 1).",
    )
    zone_group.add_argument(
        "--zone2-name",
        default="Zone 2",
        help="Display name for Zone 2 / Input 2 (default: Zone 2).",
    )
    zone_group.add_argument(
        "--zone1-threshold",
        type=float,
        default=None,
        help="Override RMS trigger threshold in dBFS for Zone 1.",
    )
    zone_group.add_argument(
        "--zone2-threshold",
        type=float,
        default=None,
        help="Override RMS trigger threshold in dBFS for Zone 2.",
    )
    zone_group.add_argument(
        "--zone1-mode",
        choices=VALID_SENSOR_MODES,
        default="microphone",
        help="Sensor mode for Zone 1 (microphone, contact, or contact_tamper; default: microphone).",
    )
    zone_group.add_argument(
        "--zone2-mode",
        choices=VALID_SENSOR_MODES,
        default="microphone",
        help="Sensor mode for Zone 2 (microphone, contact, or contact_tamper; default: microphone).",
    )
    zone_group.add_argument(
        "--pre-trigger",
        type=float,
        default=3.0,
        help="Pre-trigger audio buffer in seconds (default: 3.0).",
    )
    zone_group.add_argument(
        "--post-trigger",
        type=float,
        default=5.0,
        help="Post-trigger recording hold time in seconds (default: 5.0).",
    )
    zone_group.add_argument(
        "--max-clip",
        type=float,
        default=60.0,
        help="Maximum single clip duration in seconds (default: 60.0).",
    )

    # Siren options
    siren_group = parser.add_argument_group("Audible Siren")
    siren_group.add_argument(
        "--no-siren",
        action="store_true",
        help="Start with the audible siren disabled (can be toggled in the web UI).",
    )
    siren_group.add_argument(
        "--siren-duration",
        type=float,
        default=5.0,
        help="Siren playback duration in seconds (default: 5.0).",
    )
    siren_group.add_argument(
        "--siren-volume",
        type=float,
        default=0.8,
        help="Siren volume from 0.0 to 1.0 (default: 0.8).",
    )
    siren_group.add_argument(
        "--siren-cooldown",
        type=float,
        default=2.0,
        help="Post-siren trigger suppression cooldown in seconds (default: 2.0).",
    )

    # Smart Filter options
    smart_group = parser.add_argument_group("Smart Audio Intelligence")
    smart_group.add_argument(
        "--no-smart-filter",
        action="store_true",
        help="Disable offline YAMNet AI sound classification (use raw dBFS threshold).",
    )
    smart_group.add_argument(
        "--highpass-hz",
        type=float,
        default=200.0,
        help="High-pass filter cutoff in Hz to cut street rumble (0 disables, default: 200).",
    )
    smart_group.add_argument(
        "--min-snr",
        type=float,
        default=10.0,
        help="Minimum dB above adaptive ambient noise floor to trigger (default: 10.0).",
    )

    # CLI-only options
    cli_group = parser.add_argument_group("CLI Mode")
    cli_group.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Stop automatically after N seconds (CLI mode only).",
    )
    cli_group.add_argument(
        "--no-meter",
        action="store_true",
        help="Disable live dB meter output in CLI mode.",
    )

    return parser


def build_config(args: argparse.Namespace) -> MonitorConfig:
    z1_thresh = args.threshold if args.zone1_threshold is None else args.zone1_threshold
    z2_thresh = args.threshold if args.zone2_threshold is None else args.zone2_threshold
    num_zones = max(1, int(args.zones))

    zone_list: list[ZoneConfig] = []
    for idx in range(num_zones):
        if idx == 0:
            name = args.zone1_name
            thresh = z1_thresh
            mode = args.zone1_mode
        elif idx == 1:
            name = args.zone2_name
            thresh = z2_thresh
            mode = args.zone2_mode
        else:
            name = f"Zone {idx + 1}"
            thresh = args.threshold
            mode = "microphone"
        zone_list.append(
            ZoneConfig(
                name=name,
                slug=f"zone{idx + 1}",
                channel_index=idx,
                threshold_db=thresh,
                sensor_mode=mode,
                pre_trigger_seconds=args.pre_trigger,
                post_trigger_seconds=args.post_trigger,
                max_clip_seconds=args.max_clip,
            )
        )
    zones = tuple(zone_list)

    siren_cfg = SirenConfig(
        enabled=not args.no_siren,
        duration_seconds=args.siren_duration,
        volume=args.siren_volume,
        cooldown_seconds=args.siren_cooldown,
        samplerate=args.samplerate,
    )

    smart_cfg = SmartFilterConfig(
        enabled=not args.no_smart_filter,
        highpass_enabled=args.highpass_hz >= 10.0,
        highpass_hz=args.highpass_hz,
        adaptive_floor_enabled=args.min_snr > 0.0,
        min_snr_db=args.min_snr,
    )

    return MonitorConfig(
        device=args.device,
        samplerate=args.samplerate,
        blocksize=args.blocksize,
        recordings_dir=args.recordings_dir,
        show_meter=not args.no_meter,
        duration=args.duration,
        zones=zones,
        siren=siren_cfg,
        smart_filter=smart_cfg,
    )


def _print_input_devices(selector: Optional[str | int] = None) -> int:
    devices = list_input_devices()
    if not devices:
        print("No PortAudio input devices found.")
        return 1

    selected_idx: Optional[int] = None
    try:
        selected_idx = resolve_input_device(selector=selector, min_channels=2).index
    except Exception:
        pass

    print("Available PortAudio input devices:")
    for dev in devices:
        marker = " *" if dev.index == selected_idx else "  "
        print(
            f"{marker} [{dev.index:>2}] {dev.name} "
            f"({dev.hostapi}) | {dev.max_input_channels} ch | {dev.default_samplerate} Hz"
        )
    if selected_idx is not None:
        print("\n(*) Auto-selected device for 2-channel monitoring.")
    return 0


def _run_cli(config: MonitorConfig) -> int:
    monitor = AudioSecurityMonitor(config)

    def _handle_sig(_signum, _frame) -> None:
        monitor.request_stop()

    signal.signal(signal.SIGINT, _handle_sig)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_sig)

    try:
        monitor.run()
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    return 0


def _run_web(
    config: MonitorConfig,
    host: str,
    port: int,
    enable_lan_https: bool = False,
    https_port: int = 8443,
    certs_dir: Path = Path("certs"),
    settings_file: Optional[Path] = Path("settings.json"),
    load_saved: bool = True,
    api_token: Optional[str] = None,
) -> int:
    import asyncio

    import uvicorn

    from .notifier import AlertNotifier
    from .settings import NotifierConfig, SecurityModeConfig, apply_saved_settings, load_settings
    from .tls import ensure_local_tls_cert
    from .web import create_app

    config.show_meter = False
    sec_cfg = SecurityModeConfig()
    not_cfg = NotifierConfig()
    if load_saved and settings_file is not None:
        try:
            saved = load_settings(settings_file)
            if saved is not None:
                sec_cfg, not_cfg = apply_saved_settings(config, saved)
        except ValueError as exc:
            print(
                f"[ERROR] {exc} — refusing to overwrite corrupted settings; fix or remove {settings_file}.",
                file=sys.stderr,
            )
            return 1

    active_https_port: Optional[int] = None
    cert_path: Optional[Path] = None
    key_path: Optional[Path] = None
    lan_ips: list[str] = []

    if enable_lan_https and https_port > 0:
        try:
            cert_path, key_path, lan_ips = ensure_local_tls_cert(certs_dir)
            active_https_port = https_port
        except Exception as exc:
            print(f"[WARN] Could not initialize local HTTPS for phone mic streaming: {exc}", file=sys.stderr)

    app = create_app(
        config=config,
        autostart=True,
        https_port=active_https_port,
        http_port=port,
        settings_path=settings_file,
        api_token=api_token,
    )
    # Apply hydrated security & notifier configs onto the created monitor
    app.state.monitor.security = sec_cfg
    app.state.monitor.notifier = AlertNotifier(not_cfg)

    token = app.state.api_token
    print(f"Audio Security Dashboard -> http://{host}:{port}/?token={token}")
    print(f"API Access Token         -> {token}")
    if active_https_port is not None and cert_path is not None and key_path is not None:
        primary_ip = lan_ips[0] if lan_ips else "127.0.0.1"
        print(f"Phone Mic Node (HTTPS)   -> https://{primary_ip}:{active_https_port}/phone?token={token}")

        async def _serve_dual() -> None:
            http_cfg = uvicorn.Config(app, host=host, port=port, log_level="info")
            https_cfg = uvicorn.Config(
                app,
                host="0.0.0.0",
                port=active_https_port,
                ssl_certfile=str(cert_path),
                ssl_keyfile=str(key_path),
                lifespan="off",
                log_level="info",
            )
            http_srv = uvicorn.Server(http_cfg)
            https_srv = uvicorn.Server(https_cfg)
            https_srv.install_signal_handlers = lambda: None  # type: ignore[method-assign]

            async def _run_http() -> None:
                try:
                    await http_srv.serve()
                finally:
                    https_srv.should_exit = True

            async def _run_https() -> None:
                try:
                    await https_srv.serve()
                except OSError as exc:
                    print(f"[WARN] Companion HTTPS port {active_https_port} failed: {exc}", file=sys.stderr)

            await asyncio.gather(_run_http(), _run_https())

        asyncio.run(_serve_dual())
    else:
        uvicorn.run(app, host=host, port=port, log_level="info")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_devices:
        return _print_input_devices(selector=args.device)

    config = build_config(args)
    if args.cli:
        return _run_cli(config)
    return _run_web(
        config,
        host=args.host,
        port=args.port,
        enable_lan_https=args.enable_lan_https,
        https_port=args.https_port,
        certs_dir=args.certs_dir,
        settings_file=args.settings_file,
        load_saved=not args.no_load_settings,
        api_token=args.api_token,
    )


if __name__ == "__main__":
    raise SystemExit(main())
