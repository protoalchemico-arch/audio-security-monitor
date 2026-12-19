"""Asynchronous push notification dispatcher for ntfy.sh, Telegram, and Discord."""

from __future__ import annotations

import queue
import re
import threading
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

import httpx

from .settings import NotifierConfig

ALLOWED_NTFY_HOSTS: frozenset[str] = frozenset({"ntfy.sh"})
ALLOWED_DISCORD_HOSTS: frozenset[str] = frozenset({"discord.com", "discordapp.com"})
ALLOWED_TELEGRAM_HOSTS: frozenset[str] = frozenset({"api.telegram.org"})

_TELEGRAM_TOKEN_RE = re.compile(r"^\d{5,16}:[A-Za-z0-9_-]{20,128}$")
_TELEGRAM_CHAT_ID_RE = re.compile(r"^-?\d{1,24}$")


def validate_notifier_url(
    url: str,
    allowed_hosts: frozenset[str],
    *,
    field_name: str = "URL",
    required_path_prefix: str = "/",
) -> str:
    """Validate an outbound notifier URL against HTTPS-only and strict host/path allowlists."""
    cleaned = str(url or "").strip()
    if not cleaned:
        return ""
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() != "https":
        raise ValueError(f"{field_name} must use https:// (got {parsed.scheme!r}).")
    if parsed.username or parsed.password:
        raise ValueError(f"{field_name} must not contain embedded credentials.")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"{field_name} has an invalid port.") from exc
    if port not in (None, 443):
        raise ValueError(f"{field_name} must use default HTTPS port 443.")
    hostname = (parsed.hostname or "").lower().rstrip(".")
    if hostname not in allowed_hosts:
        allowed_str = ", ".join(sorted(allowed_hosts))
        raise ValueError(f"{field_name} host {hostname!r} is not allowlisted (allowed: {allowed_str}).")
    path = parsed.path or ""
    if ".." in path or not path.startswith(required_path_prefix) or len(path.strip("/")) == 0:
        raise ValueError(f"{field_name} must include a valid path starting with {required_path_prefix!r}.")
    return cleaned


def validate_telegram_token(token: str) -> str:
    cleaned = str(token or "").strip()
    if not cleaned:
        return ""
    if not _TELEGRAM_TOKEN_RE.match(cleaned):
        raise ValueError("Invalid Telegram bot token format.")
    return cleaned


def validate_telegram_chat_id(chat_id: str) -> str:
    cleaned = str(chat_id or "").strip()
    if not cleaned:
        return ""
    if not _TELEGRAM_CHAT_ID_RE.match(cleaned):
        raise ValueError("Telegram chat_id must be a numeric ID.")
    return cleaned


class AlertNotifier:
    """Thread-safe background notifier sending alerts and optional WAV clips."""

    def __init__(self, config: Optional[NotifierConfig] = None) -> None:
        self._lock = threading.Lock()
        cfg = config or NotifierConfig()
        # Defense-in-depth: sanitize any persisted/injected URLs on load
        try:
            cfg.ntfy_url = validate_notifier_url(cfg.ntfy_url, ALLOWED_NTFY_HOSTS, field_name="ntfy_url")
        except ValueError:
            cfg.ntfy_url = ""
        try:
            cfg.discord_webhook_url = validate_notifier_url(
                cfg.discord_webhook_url,
                ALLOWED_DISCORD_HOSTS,
                field_name="discord_webhook_url",
                required_path_prefix="/api/webhooks/",
            )
        except ValueError:
            cfg.discord_webhook_url = ""
        try:
            cfg.telegram_bot_token = validate_telegram_token(cfg.telegram_bot_token)
        except ValueError:
            cfg.telegram_bot_token = ""
        try:
            cfg.telegram_chat_id = validate_telegram_chat_id(cfg.telegram_chat_id)
        except ValueError:
            cfg.telegram_chat_id = ""

        self._config = cfg
        self._queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=64)
        self._sent_count: int = 0
        self._last_error: Optional[str] = None
        self._thread = threading.Thread(target=self._worker, name="alert-notifier", daemon=True)
        self._thread.start()

    def get_config(self) -> NotifierConfig:
        with self._lock:
            return NotifierConfig(**self._config.__dict__)

    def snapshot(self, *, mask_secrets: bool = True) -> dict[str, Any]:
        with self._lock:
            return {
                **self._config.to_dict(mask_secrets=mask_secrets),
                "sent_count": self._sent_count,
                "last_error": self._last_error,
            }

    def update_config(
        self,
        *,
        enabled: Optional[bool] = None,
        ntfy_url: Optional[str] = None,
        telegram_bot_token: Optional[str] = None,
        telegram_chat_id: Optional[str] = None,
        discord_webhook_url: Optional[str] = None,
        attach_wav: Optional[bool] = None,
        confirm_attach_wav: bool = False,
    ) -> dict[str, Any]:
        # Validate every supplied URL/credential before mutating state
        clean_ntfy = (
            validate_notifier_url(ntfy_url, ALLOWED_NTFY_HOSTS, field_name="ntfy_url")
            if ntfy_url is not None
            else None
        )
        clean_discord = (
            validate_notifier_url(
                discord_webhook_url,
                ALLOWED_DISCORD_HOSTS,
                field_name="discord_webhook_url",
                required_path_prefix="/api/webhooks/",
            )
            if (discord_webhook_url is not None and "••••" not in discord_webhook_url)
            else None
        )
        clean_tg_token = (
            validate_telegram_token(telegram_bot_token)
            if (telegram_bot_token is not None and "••••" not in telegram_bot_token)
            else None
        )
        clean_tg_chat = (
            validate_telegram_chat_id(telegram_chat_id)
            if telegram_chat_id is not None
            else None
        )

        with self._lock:
            if attach_wav is True and not self._config.attach_wav and not confirm_attach_wav:
                raise ValueError(
                    "Enabling outbound WAV attachments requires explicit confirmation (confirm_attach_wav=true)."
                )
            if enabled is not None:
                self._config.enabled = bool(enabled)
            if clean_ntfy is not None:
                self._config.ntfy_url = clean_ntfy
            if clean_tg_token is not None:
                self._config.telegram_bot_token = clean_tg_token
            if clean_tg_chat is not None:
                self._config.telegram_chat_id = clean_tg_chat
            if clean_discord is not None:
                self._config.discord_webhook_url = clean_discord
            if attach_wav is not None:
                self._config.attach_wav = bool(attach_wav)
            self._last_error = None
        return self.snapshot()

    def notify_alert(self, title: str, message: str) -> None:
        cfg = self.get_config()
        if not cfg.enabled:
            return
        try:
            self._queue.put_nowait({"kind": "text", "title": title, "message": message})
        except queue.Full:
            pass

    def notify_clip(self, title: str, message: str, wav_path: Path) -> None:
        cfg = self.get_config()
        if not cfg.enabled or not cfg.attach_wav:
            return
        try:
            self._queue.put_nowait(
                {"kind": "clip", "title": title, "message": message, "wav_path": Path(wav_path)}
            )
        except queue.Full:
            pass

    def send_test(self) -> tuple[bool, str]:
        """Synchronously dispatch a test notification to all configured channels."""
        cfg = self.get_config()
        if not (cfg.ntfy_url or (cfg.telegram_bot_token and cfg.telegram_chat_id) or cfg.discord_webhook_url):
            return False, "Configure at least one channel (ntfy URL, Telegram, or Discord) first."
        errors = self._dispatch(
            cfg,
            title="Audio Security Test",
            message="Test notification from Audio Security Monitor — remote alerts are working.",
            wav_path=None,
        )
        if errors:
            msg = "; ".join(errors)
            with self._lock:
                self._last_error = msg
            return False, msg
        with self._lock:
            self._sent_count += 1
            self._last_error = None
        return True, "Test notification sent!"

    def _worker(self) -> None:
        while True:
            item = self._queue.get()
            try:
                cfg = self.get_config()
                if not cfg.enabled:
                    continue
                errors = self._dispatch(
                    cfg,
                    title=item["title"],
                    message=item["message"],
                    wav_path=item.get("wav_path"),
                )
                with self._lock:
                    if errors:
                        self._last_error = "; ".join(errors)
                    else:
                        self._sent_count += 1
                        self._last_error = None
            except Exception as exc:
                with self._lock:
                    self._last_error = str(exc)
            finally:
                self._queue.task_done()

    def _dispatch(
        self,
        cfg: NotifierConfig,
        *,
        title: str,
        message: str,
        wav_path: Optional[Path],
    ) -> list[str]:
        errors: list[str] = []
        # Disable redirects to prevent SSRF bypass via open redirects
        with httpx.Client(timeout=10.0, follow_redirects=False) as client:
            if cfg.ntfy_url and wav_path is None:
                try:
                    safe_ntfy = validate_notifier_url(cfg.ntfy_url, ALLOWED_NTFY_HOSTS, field_name="ntfy_url")
                    resp = client.post(
                        safe_ntfy,
                        content=message.encode("utf-8"),
                        headers={
                            "Title": title,
                            "Priority": "high",
                            "Tags": "rotating_light",
                        },
                    )
                    if resp.status_code >= 300:
                        errors.append(f"ntfy HTTP {resp.status_code}")
                except Exception as exc:
                    errors.append(f"ntfy: {exc}")

            if cfg.telegram_bot_token and cfg.telegram_chat_id:
                try:
                    safe_tok = validate_telegram_token(cfg.telegram_bot_token)
                    safe_chat = validate_telegram_chat_id(cfg.telegram_chat_id)
                    base = f"https://api.telegram.org/bot{safe_tok}"
                    validate_notifier_url(f"{base}/sendMessage", ALLOWED_TELEGRAM_HOSTS, field_name="telegram")
                    if wav_path is not None and wav_path.is_file():
                        with wav_path.open("rb") as fh:
                            resp = client.post(
                                f"{base}/sendAudio",
                                data={"chat_id": safe_chat, "caption": f"{title}\n{message}"},
                                files={"audio": (wav_path.name, fh, "audio/wav")},
                            )
                    else:
                        resp = client.post(
                            f"{base}/sendMessage",
                            json={"chat_id": safe_chat, "text": f"🚨 {title}\n{message}"},
                        )
                    if resp.status_code >= 300:
                        errors.append(f"Telegram HTTP {resp.status_code}")
                except Exception as exc:
                    errors.append(f"Telegram: {exc}")

            if cfg.discord_webhook_url:
                try:
                    safe_discord = validate_notifier_url(
                        cfg.discord_webhook_url,
                        ALLOWED_DISCORD_HOSTS,
                        field_name="discord_webhook_url",
                        required_path_prefix="/api/webhooks/",
                    )
                    if wav_path is not None and wav_path.is_file():
                        with wav_path.open("rb") as fh:
                            resp = client.post(
                                safe_discord,
                                data={"content": f"🚨 **{title}**\n{message}"},
                                files={"file": (wav_path.name, fh, "audio/wav")},
                            )
                    else:
                        resp = client.post(
                            safe_discord,
                            json={"content": f"🚨 **{title}**\n{message}"},
                        )
                    if resp.status_code >= 300:
                        errors.append(f"Discord HTTP {resp.status_code}")
                except Exception as exc:
                    errors.append(f"Discord: {exc}")
        return errors
