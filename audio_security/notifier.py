"""Asynchronous push notification dispatcher for ntfy.sh, Telegram, and Discord."""

from __future__ import annotations

import queue
import threading
from pathlib import Path
from typing import Any, Optional

import httpx

from .settings import NotifierConfig


class AlertNotifier:
    """Thread-safe background notifier sending alerts and optional WAV clips."""

    def __init__(self, config: Optional[NotifierConfig] = None) -> None:
        self._lock = threading.Lock()
        self._config = config or NotifierConfig()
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
    ) -> dict[str, Any]:
        with self._lock:
            if enabled is not None:
                self._config.enabled = bool(enabled)
            if ntfy_url is not None:
                self._config.ntfy_url = ntfy_url.strip()
            if telegram_bot_token is not None and "••••" not in telegram_bot_token:
                self._config.telegram_bot_token = telegram_bot_token.strip()
            if telegram_chat_id is not None:
                self._config.telegram_chat_id = telegram_chat_id.strip()
            if discord_webhook_url is not None and "••••" not in discord_webhook_url:
                self._config.discord_webhook_url = discord_webhook_url.strip()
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
        with httpx.Client(timeout=10.0) as client:
            if cfg.ntfy_url and wav_path is None:
                try:
                    resp = client.post(
                        cfg.ntfy_url,
                        content=message.encode("utf-8"),
                        headers={
                            "Title": title,
                            "Priority": "high",
                            "Tags": "rotating_light",
                        },
                    )
                    if resp.status_code >= 400:
                        errors.append(f"ntfy HTTP {resp.status_code}")
                except Exception as exc:
                    errors.append(f"ntfy: {exc}")

            if cfg.telegram_bot_token and cfg.telegram_chat_id:
                try:
                    base = f"https://api.telegram.org/bot{cfg.telegram_bot_token}"
                    if wav_path is not None and wav_path.is_file():
                        with wav_path.open("rb") as fh:
                            resp = client.post(
                                f"{base}/sendAudio",
                                data={"chat_id": cfg.telegram_chat_id, "caption": f"{title}\n{message}"},
                                files={"audio": (wav_path.name, fh, "audio/wav")},
                            )
                    else:
                        resp = client.post(
                            f"{base}/sendMessage",
                            json={"chat_id": cfg.telegram_chat_id, "text": f"🚨 {title}\n{message}"},
                        )
                    if resp.status_code >= 400:
                        errors.append(f"Telegram HTTP {resp.status_code}")
                except Exception as exc:
                    errors.append(f"Telegram: {exc}")

            if cfg.discord_webhook_url:
                try:
                    if wav_path is not None and wav_path.is_file():
                        with wav_path.open("rb") as fh:
                            resp = client.post(
                                cfg.discord_webhook_url,
                                data={"content": f"🚨 **{title}**\n{message}"},
                                files={"file": (wav_path.name, fh, "audio/wav")},
                            )
                    else:
                        resp = client.post(
                            cfg.discord_webhook_url,
                            json={"content": f"🚨 **{title}**\n{message}"},
                        )
                    if resp.status_code >= 400:
                        errors.append(f"Discord HTTP {resp.status_code}")
                except Exception as exc:
                    errors.append(f"Discord: {exc}")
        return errors
