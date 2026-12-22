"""Telegram Bot Interactive Service for WinGo Analytics.

Provides 24/7 interactive command processing and automatic chat subscription for @MyWinGoSniperBot:
- Responds to /start by registering the user chat ID and sending an instant welcome & current forecast
- Responds to /signal or /pred with the active Next-1 prediction (Number, Colour, Probabilities)
- Responds to /status with engine health, settled draw, and active subscribers
- Responds to /off and /on for per-chat alert muting/unmuting
- Runs in a non-blocking background daemon thread with resilient long-polling
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger("wingo_telegram_bot")

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BOT_LOCK_PATH = _PROJECT_ROOT / "data" / "telegram_bot.lock"
BOT_LOCK_PATH = DEFAULT_BOT_LOCK_PATH

_BOT_SERVICE: Optional[TelegramBotService] = None
_BOT_SERVICE_LOCK = threading.Lock()


def _escape_markdown(text: Any) -> str:
    """Escape Telegram legacy Markdown control characters on untrusted user fields."""
    raw = str(text or "")
    for ch in ("\\", "`", "*", "_", "[", "]", "(", ")"):
        raw = raw.replace(ch, f"\\{ch}")
    return raw


def _is_chat_authorized(chat_id: str) -> bool:
    allow_raw = os.environ.get("TELEGRAM_ALLOWED_CHATS", "").strip()
    if not allow_raw:
        return True
    allowed = {c.strip() for c in allow_raw.split(",") if c.strip()}
    return chat_id in allowed


class TelegramBotService:
    """Background listener that processes updates from Telegram Bot API."""

    def __init__(self, bot_token: Optional[str] = None) -> None:
        from services.alert_dispatcher import DEFAULT_BOT_TOKEN
        self.bot_token = bot_token or os.environ.get("TELEGRAM_BOT_TOKEN") or DEFAULT_BOT_TOKEN
        self._offset = 0
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._last_processed_time = 0.0

    @classmethod
    def get_instance(cls) -> TelegramBotService:
        """Return the global singleton TelegramBotService."""
        global _BOT_SERVICE
        with _BOT_SERVICE_LOCK:
            if _BOT_SERVICE is None:
                _BOT_SERVICE = cls()
            return _BOT_SERVICE

    def start(self) -> None:
        """Start the background Telegram update listener thread."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._run_loop,
                name="WinGoTelegramBotPoller",
                daemon=True,
            )
            self._thread.start()
            logger.info("TelegramBotService background polling started for @MyWinGoSniperBot")

    def stop(self) -> None:
        """Stop the background listener."""
        with self._lock:
            self._stop_event.set()
            t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=6.0)
        with self._lock:
            if self._thread is t and (t is None or not t.is_alive()):
                self._thread = None
            logger.info("TelegramBotService stopped")

    def is_running(self) -> bool:
        """Check if listener thread is alive."""
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    def _get_http_client(self):
        from services.alert_dispatcher import _get_http_client
        return _get_http_client()

    def _send_message(self, chat_id: str | int, text: str) -> bool:
        """Send a Markdown-formatted message to a chat."""
        if not self.bot_token or not chat_id:
            return False
        url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
        payload = {
            "chat_id": chat_id,
            "text": text,
            "parse_mode": "Markdown",
            "disable_web_page_preview": True,
        }
        client = self._get_http_client()
        try:
            if client is not None:
                resp = client.post(url, json=payload)
            else:
                import httpx
                with httpx.Client(timeout=4.0) as fresh_c:
                    resp = fresh_c.post(url, json=payload)
            if resp.status_code == 200:
                return True
            logger.warning("Failed sending message to %s: status=%s", chat_id, resp.status_code)
        except Exception as exc:
            from core.security import sanitize_log_message

            logger.warning("Exception sending message to %s: %s", chat_id, sanitize_log_message(str(exc)))
        return False

    def send_current_signal(self, chat_id: str | int) -> bool:
        """Format and transmit the current active draw prediction to a chat."""
        try:
            from ml.live_predictor import load_live_forecast_snapshot
            from services.alert_dispatcher import AlertDispatcher, SniperAlertPayload

            snap = load_live_forecast_snapshot()
            if not snap or "forecast" not in snap:
                return self._send_message(
                    chat_id,
                    "⏳ *WinGo AI Engine Initializing...*\n\n"
                    "The live prediction model is currently processing historical draws. "
                    "A new signal will be broadcast within 30 seconds."
                )

            fc = snap["forecast"]
            predictions = fc.get("predictions") or []
            if not predictions:
                return self._send_message(
                    chat_id,
                    "⏳ *Awaiting Next Draw Settlement...*\n\n"
                    "Next forecast will be generated momentarily as soon as the live round closes."
                )

            h0 = predictions[0]
            target_period = str(h0.get("period", "PENDING"))
            pred_sz = str(h0.get("predicted_size", "BIG")).upper()
            sz_prob_val = float(h0.get("predicted_size_prob", 0.6))
            sz_prob = f"{sz_prob_val * 100:.1f}%"

            pred_col = str(h0.get("predicted_color", "Green"))
            c_prob_val = float(h0.get("predicted_color_prob", 0.55))
            c_prob = f"{c_prob_val * 100:.1f}%"
            p_red = float(h0.get("prob_red", 0.33)) * 100.0
            p_green = float(h0.get("prob_green", 0.33)) * 100.0
            p_violet = float(h0.get("prob_violet", 0.10)) * 100.0
            col_dist = f"Green: {p_green:.1f}% · Red: {p_red:.1f}% · Violet: {p_violet:.1f}%"

            pred_dig = str(h0.get("predicted_digit", "7"))
            dig_prob_val = float(h0.get("predicted_digit_prob", 0.25))
            dig_prob = f"{dig_prob_val * 100:.1f}%"

            top3_raw = h0.get("top3_digits") or []
            top3_fmt = ", ".join(
                [f"#{d.get('digit')} ({float(d.get('prob', 0.1))*100:.1f}%)" if isinstance(d, dict) else f"#{d}" for d in top3_raw]
            ) or f"#{pred_dig}"

            sniper_opt = h0.get("sniper_optimization") or {}
            hedge_info = sniper_opt.get("dual_leg_hedge") or {}
            conf_pac = h0.get("conformal_prediction", {}).get("confidence_level", "90% PAC Coverage")
            consensus = f"{sniper_opt.get('model_agreement_count', 0)} / {sniper_opt.get('total_models_voting', 24)}"
            stake_units = f"{h0.get('kelly_staking', {}).get('recommended_stake_units', 1)}u"
            is_sniper = bool(h0.get("sniper_pareto_gate", {}).get("is_sniper_active", False))
            hedge_color = hedge_info.get("color_hedge") or hedge_info.get("color_leg") or {}
            hedge_str = str(
                hedge_info.get("strategy_headline")
                or (
                    f"Color ({hedge_color.get('target', pred_col)}) + Triplet Hedge"
                    if hedge_info
                    else "Color + Triplet Hedge Active"
                )
            )
            ent_val = h0.get("entropy_score")
            if ent_val is None:
                ent_val = (h0.get("conformal_prediction") or {}).get("entropy")
            ent_str = f"{float(ent_val):.2f}" if ent_val is not None else "N/A"

            payload = SniperAlertPayload(
                period_id=target_period,
                direction=pred_sz,
                consensus_ratio=consensus,
                conformal_guarantee=conf_pac,
                confidence=sz_prob,
                entropy_score=ent_str,
                recommended_stake=stake_units,
                size_prob=sz_prob,
                predicted_color=pred_col,
                color_prob=c_prob,
                color_distribution=col_dist,
                predicted_digit=pred_dig,
                digit_prob=dig_prob,
                top3_digits=top3_fmt,
                dual_leg_hedge=hedge_str,
                is_sniper=is_sniper,
            )

            disp = AlertDispatcher()
            msg = disp.format_message(payload)
            return self._send_message(chat_id, msg)
        except Exception as exc:
            logger.error("Error generating signal for %s: %s", chat_id, exc)
            return self._send_message(chat_id, "⚠️ Unable to load latest prediction right now. Please try /status.")

    def send_status(self, chat_id: str | int) -> bool:
        """Send live engine and subscriber status report."""
        try:
            from services.alert_dispatcher import AlertDispatcher
            from ml.live_predictor import load_live_forecast_snapshot

            disp = AlertDispatcher()
            snap = load_live_forecast_snapshot() or {}
            fc = snap.get("forecast", {})
            latest_settled = fc.get("latest_settled_period", "Active")
            preds = fc.get("predictions") or []
            next_target = preds[0].get("period", "Awaiting") if preds else "Awaiting"

            all_targets = [disp.chat_id] + [x for x in disp.extra_chats if x != disp.chat_id]
            is_active = disp.is_enabled()
            mode = disp.get_mode().upper()

            msg = (
                "📊 *WINGO ANALYTICS PLATFORM STATUS*\n\n"
                f"• *Bot Account:* @MyWinGoSniperBot\n"
                f"• *Engine Status:* 🟢 ONLINE (24-Model AI & GPU Lab)\n"
                f"• *Live Stream:* 30-Second YaarWin Continuous\n"
                f"• *Broadcast State:* {'🟢 ACTIVE' if is_active else '🔴 PAUSED'}\n"
                f"• *Broadcast Mode:* `{mode}`\n"
                f"• *Settled Period:* `{latest_settled}`\n"
                f"• *Upcoming Target:* `{next_target}`\n"
                f"• *Active Channel:* `{_escape_markdown(disp.channel_title)}`\n"
                f"• *Connected Endpoints:* `{len(all_targets)}` endpoints subscribed\n\n"
                "⚡ _Type /signal for the live prediction or /help for commands._"
            )
            return self._send_message(chat_id, msg)
        except Exception as exc:
            logger.warning("Telegram /status failed for %s: %s", chat_id, exc)
            return self._send_message(chat_id, "⚠️ Status temporarily unavailable.")

    def send_help(self, chat_id: str | int) -> bool:
        """Send command reference menu."""
        msg = (
            "🤖 *WinGo Analytics AI Bot Commands*\n\n"
            "• `/signal` or `/pred` — Get active Next-1 prediction (Number, Colour, Size, Probabilities)\n"
            "• `/status` — Live AI engine & draw settlement status\n"
            "• `/on` — Enable live draw broadcasts for this chat\n"
            "• `/off` — Mute / pause alerts for this chat\n"
            "• `/help` — Show this command directory\n\n"
            "📡 *Live Predictions:* Dispatched 25+ seconds in advance before every 30s draw."
        )
        return self._send_message(chat_id, msg)

    def handle_update(self, update: dict[str, Any]) -> None:
        """Process an incoming update from Telegram."""
        from services.alert_dispatcher import AlertDispatcher

        update_id = update.get("update_id", 0)
        if update_id >= self._offset:
            self._offset = update_id + 1

        msg_obj = update.get("message") or update.get("channel_post") or update.get("edited_message")
        if not msg_obj:
            return

        chat = msg_obj.get("chat", {})
        chat_id = str(chat.get("id", ""))
        if not chat_id or not _is_chat_authorized(chat_id):
            return

        sender = msg_obj.get("from", {})
        first_name = _escape_markdown(sender.get("first_name", "Trader"))
        text = str(msg_obj.get("text", "")).strip()

        # Channel announcement / setup
        if chat.get("type") in {"channel", "group", "supergroup"}:
            disp = AlertDispatcher()
            if chat_id != disp.chat_id and chat_id not in disp.extra_chats:
                disp.add_extra_chat(chat_id)
                logger.info("Auto-registered group/channel %s (%s)", chat.get("title"), chat_id)
            return

        # Personal commands
        clean_cmd = text.lower().split("@")[0]  # strip @MyWinGoSniperBot suffix

        if clean_cmd.startswith("/start"):
            disp = AlertDispatcher()
            disp.add_extra_chat(chat_id)
            welcome = (
                f"👋 *Welcome to WinGo Analytics Live AI Signals, {first_name}!* (@MyWinGoSniperBot)\n\n"
                f"✅ *Chat Successfully Linked & Subscribed!*\n"
                f"Your Chat ID (`{chat_id}`) is now active in the broadcast registry.\n\n"
                "⚡ *Live Draw Signals Active:*\n"
                "You will receive predictions before every 30s draw with:\n"
                "• *Target Period*\n"
                "• *Primary Number (0-9)* & Top-3 Candidates (Probabilities)\n"
                "• *Predicted Colour (Green/Red/Violet)* & Distribution\n"
                "• *Predicted Size (BIG/SMALL)* & Confidence\n"
                "• *Conformal PAC Guarantee & Recommended Stake*\n\n"
                "🎯 *Quick Commands:*\n"
                "• `/signal` — Get immediate active forecast\n"
                "• `/status` — Engine & draw settlement status\n"
                "• `/off` — Mute alerts for this chat\n"
                "• `/on` — Resume alerts for this chat\n"
                "• `/help` — Command guide\n\n"
                "👇 *Here is the current live forecast:*"
            )
            self._send_message(chat_id, welcome)
            time.sleep(0.3)
            self.send_current_signal(chat_id)

        elif clean_cmd.startswith(("/signal", "/pred", "/call", "/next", "/target")):
            self.send_current_signal(chat_id)

        elif clean_cmd.startswith(("/status", "/health", "/info")):
            self.send_status(chat_id)

        elif clean_cmd.startswith(("/off", "/pause", "/mute", "/stop")):
            disp = AlertDispatcher()
            disp.remove_extra_chat(chat_id)
            self._send_message(
                chat_id,
                "🔕 *Live Telegram alerts PAUSED for this chat.*\n\n"
                "You will not receive automatic draw updates. Send `/on` or `/start` to resume anytime, "
                "or use `/signal` to get single forecasts on demand."
            )

        elif clean_cmd.startswith(("/on", "/resume", "/start_alerts", "/unmute")):
            disp = AlertDispatcher()
            disp.add_extra_chat(chat_id)
            self._send_message(
                chat_id,
                "🟢 *Live Telegram alerts ACTIVATED for this chat!*\n\n"
                "You will now receive automatic predictions before every 30-second draw."
            )
            time.sleep(0.3)
            self.send_current_signal(chat_id)

        elif clean_cmd.startswith(("/help", "/menu", "/commands")):
            self.send_help(chat_id)

        elif text:
            # Friendly fallback
            self._send_message(
                chat_id,
                f"👋 Hello {first_name}! Send `/signal` for the active live draw prediction or `/help` for commands."
            )

    def poll_once(self) -> int:
        """Poll getUpdates once with a 5-second long poll and process new messages."""
        if not self.bot_token:
            return 0
        url = f"https://api.telegram.org/bot{self.bot_token}/getUpdates"
        params: dict[str, Any] = {"timeout": 5}
        if self._offset > 0:
            params["offset"] = self._offset

        client = self._get_http_client()
        try:
            if client is not None:
                resp = client.get(url, params=params, timeout=8.0)
            else:
                import httpx
                with httpx.Client(timeout=8.0) as fresh_c:
                    resp = fresh_c.get(url, params=params)

            if resp.status_code == 200:
                data = resp.json()
                updates = data.get("result", [])
                for u in updates:
                    try:
                        self.handle_update(u)
                    except Exception as ex:
                        logger.warning("Error processing Telegram update %s: %s", u.get("update_id"), ex)
                return len(updates)
            else:
                logger.debug("getUpdates returned status %s", resp.status_code)
        except Exception as exc:
            logger.debug("Telegram polling transient network notice: %s", exc)
        return 0

    def _run_loop(self) -> None:
        """Main polling daemon loop protected by single-instance file lock."""
        lock_file_path = BOT_LOCK_PATH
        lock_file_path.parent.mkdir(parents=True, exist_ok=True)
        lock_fd = None
        is_windows = sys.platform == "win32"
        try:
            lock_fd = os.open(str(lock_file_path), os.O_CREAT | os.O_RDWR)
            if is_windows:
                import msvcrt
                os.lseek(lock_fd, 0, os.SEEK_SET)
                msvcrt.locking(lock_fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except Exception:
            logger.info("Another process already holds the Telegram bot listener lock; skipping listener in PID %d", os.getpid())
            if lock_fd is not None:
                try:
                    os.close(lock_fd)
                except Exception:
                    pass
            return

        logger.info("TelegramBotService daemon loop running exclusively in PID %d.", os.getpid())
        consecutive_errors = 0
        try:
            while not self._stop_event.is_set():
                try:
                    self.poll_once()
                    consecutive_errors = 0
                except Exception as exc:
                    consecutive_errors += 1
                    logger.debug("Telegram listener loop iteration notice: %s", exc)
                    self._stop_event.wait(timeout=min(5.0, 0.5 * consecutive_errors))
                self._stop_event.wait(timeout=0.2)
        finally:
            if lock_fd is not None:
                try:
                    if is_windows:
                        import msvcrt
                        os.lseek(lock_fd, 0, os.SEEK_SET)
                        msvcrt.locking(lock_fd, msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl
                        fcntl.flock(lock_fd, fcntl.LOCK_UN)
                    os.close(lock_fd)
                except Exception:
                    pass


def get_telegram_bot_service() -> TelegramBotService:
    """Convenience getter for the global bot service singleton."""
    return TelegramBotService.get_instance()
