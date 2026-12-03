"""
Notification dispatchers and alert broadcasting channels for CryptoGuard.
Distributes alerts to live WebSocket clients, stdout logs, and optional webhook integrations.
"""

from __future__ import annotations
import asyncio
from typing import Any, Callable, Coroutine, Dict, List, Optional
import aiohttp

from alerts.engine import Alert
from cryptoguard.logger import get_logger

logger = get_logger("alerts.channels")


class AlertDispatcher:
    """Dispatches validated alerts across multiple notification backends."""

    def __init__(
        self,
        enable_console: bool = True,
        telegram_token: Optional[str] = None,
        telegram_chat_id: Optional[str] = None,
        discord_webhook_url: Optional[str] = None,
    ):
        self.enable_console = enable_console
        self.telegram_token = telegram_token
        self.telegram_chat_id = telegram_chat_id
        self.discord_webhook_url = discord_webhook_url
        self._subscribers: List[Callable[[Alert], Coroutine[Any, Any, None]]] = []

    def subscribe(self, callback: Callable[[Alert], Coroutine[Any, Any, None]]) -> None:
        """Register an asynchronous callback listener (e.g. WebSocket broadcaster)."""
        self._subscribers.append(callback)

    async def dispatch(self, alert: Alert) -> None:
        """Broadcast alert to all registered subscribers and configured webhooks."""
        if alert.is_suppressed:
            return

        if self.enable_console:
            triggers_str = "; ".join(alert.triggers[:2])
            logger.info(
                "[SURVEILLANCE DISPATCH] %s | %s (Score: %.1f) | %s",
                alert.symbol, alert.severity, alert.risk_score, triggers_str
            )

        # 1. Notify internal subscribers (WebSocket broadcaster)
        for sub in self._subscribers:
            try:
                await sub(alert)
            except Exception as e:
                logger.error("Error dispatching alert to internal subscriber: %s", e)

        # 2. External Webhook dispatch (Telegram / Discord)
        if self.discord_webhook_url:
            asyncio.create_task(self._send_discord(alert))
        if self.telegram_token and self.telegram_chat_id:
            asyncio.create_task(self._send_telegram(alert))

    async def _send_discord(self, alert: Alert) -> None:
        """Format and post alert embed to Discord webhook."""
        try:
            payload = {
                "username": "CryptoGuard Surveillance",
                "embeds": [
                    {
                        "title": f"🚨 {alert.severity} Risk: {alert.symbol}",
                        "description": f"Risk Score: **{alert.risk_score:.1f}/100**\n" + "\n".join(f"• {t}" for t in alert.triggers),
                        "color": 0xFF0000 if alert.severity == "CRITICAL" else 0xFFA500,
                        "fields": [
                            {"name": "Symbol", "value": alert.symbol, "inline": True},
                            {"name": "Severity", "value": alert.severity, "inline": True},
                            {"name": "Alert ID", "value": alert.alert_id, "inline": True},
                        ],
                    }
                ]
            }
            async with aiohttp.ClientSession() as session:
                async with session.post(self.discord_webhook_url, json=payload, timeout=5) as resp:
                    if resp.status not in (200, 204):
                        logger.warning("Discord webhook returned status %d", resp.status)
        except Exception as e:
            logger.warning("Failed to dispatch Discord webhook: %s", e)

    async def _send_telegram(self, alert: Alert) -> None:
        """Format and send message to Telegram bot chat."""
        try:
            text = (
                f"🚨 *CryptoGuard Surveillance Alert*\n"
                f"*Symbol*: `{alert.symbol}`\n"
                f"*Severity*: *{alert.severity}*\n"
                f"*Risk Score*: `{alert.risk_score:.1f}/100`\n"
                f"*Triggers*:\n" + "\n".join(f"• {t}" for t in alert.triggers)
            )
            url = f"https://api.telegram.org/bot{self.telegram_token}/sendMessage"
            payload = {
                "chat_id": self.telegram_chat_id,
                "text": text,
                "parse_mode": "Markdown",
            }
            async with aiohttp.ClientSession() as session:
                async with session.post(url, json=payload, timeout=5) as resp:
                    if resp.status != 200:
                        logger.warning("Telegram API returned status %d", resp.status)
        except Exception as e:
            logger.warning("Failed to dispatch Telegram message: %s", e)
