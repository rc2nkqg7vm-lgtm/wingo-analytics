"""Telegram & Discord Live Alert Dispatcher for Sniper & Continuous Live Signals.

Directly transmits high-conviction sniper trade calls and continuous live draw predictions with:
- Target Draw Period
- Predicted Number (0-9) & Top-3 Candidates with Probabilities
- Predicted Colour & Probability Distribution
- Predicted Size & Probability
- Consensus & Conformal PAC Coverage Guarantee
- Staking & Dual-Leg Hedging Directives
- Live ON / OFF toggle control with persistent state
"""

from __future__ import annotations

import concurrent.futures
import json
import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Tuple

logger = logging.getLogger("wingo_alert_dispatcher")

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = _PROJECT_ROOT / "data" / "notifications_config.json"
CONFIG_PATH = DEFAULT_CONFIG_PATH
_CONFIG_LOCK = threading.RLock()

DEFAULT_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
DEFAULT_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")
DEFAULT_EXTRA_CHATS = [
    c.strip() for c in os.environ.get("TELEGRAM_EXTRA_CHATS", "").split(",") if c.strip()
]
DEFAULT_CHANNEL_TITLE = os.environ.get("TELEGRAM_CHANNEL_TITLE", "WinGo Live Signals")

_SHARED_HTTP_CLIENT = None
_HTTP_CLIENT_LOCK = threading.Lock()


def _get_http_client():
    """Return a thread-safe persistent keep-alive httpx client."""
    global _SHARED_HTTP_CLIENT
    with _HTTP_CLIENT_LOCK:
        if _SHARED_HTTP_CLIENT is None or getattr(_SHARED_HTTP_CLIENT, "is_closed", False):
            try:
                import httpx
                _SHARED_HTTP_CLIENT = httpx.Client(timeout=5.0, http2=False)
            except Exception as exc:
                logger.warning("Failed creating shared httpx client: %s", exc)
        return _SHARED_HTTP_CLIENT


@dataclass
class SniperAlertPayload:
    """Standardized payload for high-conviction sniper and continuous draw alerts."""
    period_id: str
    direction: str  # "BIG" or "SMALL"
    consensus_ratio: str  # e.g. "22 / 24"
    conformal_guarantee: str  # e.g. "90% PAC Coverage"
    confidence: str  # e.g. "84.2%"
    entropy_score: str  # e.g. "0.28"
    recommended_stake: str  # e.g. "2.5u"
    size_prob: str = "60.0%"
    predicted_color: str = "Green"
    color_prob: str = "55.0%"
    color_distribution: str = "Green: 55% · Red: 35% · Violet: 10%"
    predicted_digit: str = "7"
    digit_prob: str = "28.5%"
    top3_digits: str = "#7 (28.5%), #8 (21.0%), #3 (14.5%)"
    dual_leg_hedge: str = "Color Hedge (1.5u) + Digit Triplet (0.5u)"
    is_sniper: bool = True


class AlertDispatcher:
    """Dispatches real-time alerts to Telegram channels or webhooks with live toggle control."""

    def __init__(
        self,
        bot_token: Optional[str] = None,
        chat_id: Optional[str] = None,
        webhook_url: Optional[str] = None,
    ) -> None:
        self.bot_token = bot_token or os.environ.get("TELEGRAM_BOT_TOKEN") or DEFAULT_BOT_TOKEN
        self.chat_id = chat_id or os.environ.get("TELEGRAM_CHAT_ID") or DEFAULT_CHAT_ID
        self.webhook_url = webhook_url or os.environ.get("TELEGRAM_WEBHOOK_URL")
        self.extra_chats: list[str] = list(DEFAULT_EXTRA_CHATS)
        self.channel_title: str = DEFAULT_CHANNEL_TITLE
        self.telegram_live_enabled: bool = True
        self.telegram_mode: str = "continuous"  # "continuous" | "sniper_only"
        self.last_dispatched_period: str = ""

        self._load_config()

    def _load_config(self) -> None:
        """Load settings from notifications_config.json with resilient fallback defaults."""
        if not CONFIG_PATH.exists():
            return
        with _CONFIG_LOCK:
            try:
                if CONFIG_PATH.exists() and CONFIG_PATH.stat().st_size > 5:
                    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                        cfg = json.load(f)
                    self.bot_token = cfg.get("telegram_bot_token") or self.bot_token or DEFAULT_BOT_TOKEN
                    self.chat_id = cfg.get("telegram_chat_id") or self.chat_id or DEFAULT_CHAT_ID
                    self.webhook_url = cfg.get("webhook_url") or self.webhook_url
                    muted = {str(m).strip() for m in (cfg.get("muted_chats") or []) if str(m).strip()}
                    extra = cfg.get("telegram_extra_chats")
                    if isinstance(extra, list):
                        merged = [str(x).strip() for x in extra if str(x).strip() and str(x).strip() not in muted]
                        for d in DEFAULT_EXTRA_CHATS:
                            if d and d not in muted and d not in merged:
                                merged.append(d)
                        self.extra_chats = merged
                    else:
                        self.extra_chats = [d for d in DEFAULT_EXTRA_CHATS if d and d not in muted]
                    self.channel_title = cfg.get("channel_title") or self.channel_title or DEFAULT_CHANNEL_TITLE
                    self.telegram_live_enabled = bool(cfg.get("telegram_live_enabled", True))
                    self.telegram_mode = str(cfg.get("telegram_mode", "continuous")).lower()
                    self.last_dispatched_period = str(cfg.get("last_dispatched_period", ""))
            except Exception as e:
                logger.debug("Notifications config load notice: %s", e)

    @classmethod
    def save_config(
        cls,
        bot_token: Optional[str] = None,
        chat_id: Optional[str] = None,
        extra_chats: Optional[list[str]] = None,
        webhook_url: Optional[str] = None,
        channel_title: Optional[str] = None,
        telegram_live_enabled: Optional[bool] = None,
        telegram_mode: Optional[str] = None,
        last_dispatched_period: Optional[str] = None,
        muted_chats: Optional[list[str]] = None,
    ) -> None:
        """Persist notification credentials and toggle status atomically to data/notifications_config.json."""
        CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with _CONFIG_LOCK:
            existing: dict[str, Any] = {}
            if CONFIG_PATH.exists() and CONFIG_PATH.stat().st_size > 5:
                try:
                    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                        existing = json.load(f)
                except Exception:
                    existing = {}

            if muted_chats is not None:
                muted_set = {str(m).strip() for m in muted_chats if str(m).strip()}
                existing["muted_chats"] = sorted(muted_set)
            else:
                muted_set = {str(m).strip() for m in (existing.get("muted_chats") or []) if str(m).strip()}

            # Populate from environment defaults if not already persisted
            if ("telegram_bot_token" not in existing or not existing["telegram_bot_token"]) and DEFAULT_BOT_TOKEN:
                existing["telegram_bot_token"] = DEFAULT_BOT_TOKEN
            if ("telegram_chat_id" not in existing or not existing["telegram_chat_id"]) and DEFAULT_CHAT_ID:
                existing["telegram_chat_id"] = DEFAULT_CHAT_ID

            # Merge any non-muted environment-configured extra chats
            current_extras = [str(x).strip() for x in (existing.get("telegram_extra_chats") or []) if str(x).strip() and str(x).strip() not in muted_set]
            for d in DEFAULT_EXTRA_CHATS:
                if d and d not in muted_set and d not in current_extras:
                    current_extras.append(d)
            existing["telegram_extra_chats"] = current_extras

            if "channel_title" not in existing or not existing["channel_title"]:
                existing["channel_title"] = DEFAULT_CHANNEL_TITLE

            if bot_token is not None:
                existing["telegram_bot_token"] = bot_token
            if chat_id is not None:
                existing["telegram_chat_id"] = chat_id
            if extra_chats is not None:
                # Deduplicate while preserving order
                seen = set()
                deduped = []
                for x in extra_chats:
                    xs = str(x).strip()
                    if xs and xs not in seen:
                        seen.add(xs)
                        deduped.append(xs)
                existing["telegram_extra_chats"] = deduped
            elif "telegram_extra_chats" in existing and isinstance(existing["telegram_extra_chats"], list):
                seen = set()
                deduped = []
                for x in existing["telegram_extra_chats"]:
                    xs = str(x).strip()
                    if xs and xs not in seen:
                        seen.add(xs)
                        deduped.append(xs)
                existing["telegram_extra_chats"] = deduped
            if webhook_url is not None:
                existing["webhook_url"] = webhook_url
            if channel_title is not None:
                existing["channel_title"] = channel_title
            if telegram_live_enabled is not None:
                existing["telegram_live_enabled"] = bool(telegram_live_enabled)
            if telegram_mode is not None:
                existing["telegram_mode"] = str(telegram_mode).lower()
            if last_dispatched_period is not None:
                existing["last_dispatched_period"] = str(last_dispatched_period)

            tmp = CONFIG_PATH.parent / f"{CONFIG_PATH.stem}_{os.getpid()}_{threading.get_ident()}.tmp"
            try:
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(existing, f, indent=2)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, CONFIG_PATH)
            except Exception as exc:
                logger.warning("Failed to save alert dispatcher config atomically: %s", exc)
            finally:
                tmp.unlink(missing_ok=True)

    @classmethod
    def add_extra_chat(cls, chat_id: str | int) -> bool:
        """Add a subscriber chat ID to telegram_extra_chats atomically."""
        cid = str(chat_id).strip()
        if not cid:
            return False
        with _CONFIG_LOCK:
            existing: dict[str, Any] = {}
            if CONFIG_PATH.exists() and CONFIG_PATH.stat().st_size > 5:
                try:
                    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                        existing = json.load(f)
                except Exception:
                    existing = {}
            muted = [str(m).strip() for m in (existing.get("muted_chats") or []) if str(m).strip() and str(m).strip() != cid]
            extras = [str(x).strip() for x in (existing.get("telegram_extra_chats") or DEFAULT_EXTRA_CHATS) if str(x).strip() and str(x).strip() not in muted]
            was_muted = cid in {str(m).strip() for m in (existing.get("muted_chats") or [])}
            if cid not in extras or was_muted:
                if cid not in extras:
                    extras.append(cid)
                cls.save_config(extra_chats=extras, muted_chats=muted)
                logger.info("Added new Telegram subscriber: %s (Total: %d)", cid, len(extras))
                return True
        return False

    @classmethod
    def remove_extra_chat(cls, chat_id: str | int) -> bool:
        """Mute/remove a subscriber chat ID persistently so env defaults don't re-add it."""
        cid = str(chat_id).strip()
        if not cid:
            return False
        with _CONFIG_LOCK:
            existing: dict[str, Any] = {}
            if CONFIG_PATH.exists() and CONFIG_PATH.stat().st_size > 5:
                try:
                    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                        existing = json.load(f)
                except Exception:
                    existing = {}
            muted = [str(m).strip() for m in (existing.get("muted_chats") or []) if str(m).strip()]
            raw_extras = existing.get("telegram_extra_chats")
            extras = [str(x).strip() for x in (raw_extras if isinstance(raw_extras, list) else DEFAULT_EXTRA_CHATS) if str(x).strip()]
            for d in DEFAULT_EXTRA_CHATS:
                if d and d not in extras and d not in muted:
                    extras.append(d)
            changed = False
            if cid in extras:
                extras.remove(cid)
                changed = True
            if cid not in muted:
                muted.append(cid)
                changed = True
            if changed:
                cls.save_config(extra_chats=extras, muted_chats=muted)
                logger.info("Muted Telegram subscriber: %s (Total active: %d)", cid, len(extras))
                return True
        return False

    def is_enabled(self) -> bool:
        """Check if live Telegram broadcasting is currently toggled ON."""
        self._load_config()
        return bool(self.telegram_live_enabled)

    def set_enabled(self, enabled: bool) -> None:
        """Toggle live Telegram broadcasting ON or OFF."""
        self.telegram_live_enabled = bool(enabled)
        self.save_config(telegram_live_enabled=enabled)

    def get_mode(self) -> str:
        """Get current broadcast mode: 'continuous' or 'sniper_only'."""
        self._load_config()
        return self.telegram_mode

    def set_mode(self, mode: str) -> None:
        """Set broadcast mode: 'continuous' or 'sniper_only'."""
        clean_mode = "sniper_only" if "sniper" in mode.lower() else "continuous"
        self.telegram_mode = clean_mode
        self.save_config(telegram_mode=clean_mode)

    def get_last_dispatched_period(self) -> str:
        """Return the most recently alerted draw period ID."""
        self._load_config()
        return self.last_dispatched_period

    def set_last_dispatched_period(self, period_id: str) -> None:
        """Record period ID to prevent duplicate dispatches across processes."""
        self.last_dispatched_period = str(period_id)
        self.save_config(last_dispatched_period=str(period_id))

    def format_message(self, payload: SniperAlertPayload) -> str:
        """Format an institutional Telegram alert with Number, Colour, Size, and Probabilities."""
        stake_str = str(payload.recommended_stake).strip().lower()
        dir_str = str(payload.direction).strip().lower()
        is_capital_preserved = (
            stake_str.startswith("0")
            or stake_str in {"0u", "0.0u"}
            or "standby" in dir_str
            or "standby" in stake_str
            or "capital preserved" in dir_str
        )
        if is_capital_preserved:
            return (
                f"🛡️ *CAPITAL PRESERVED: STANDBY*\n\n"
                f"• *Target Period:* `{payload.period_id}`\n"
                f"• *Market Directive:* *STANDBY / PASS* (Recommended Stake: `0u`)\n"
                f"• *Reference Baseline:* Number #{payload.predicted_digit} · Size {payload.direction} · Colour {payload.predicted_color}\n"
                f"• *Risk Reason:* Circuit Breaker Active (Protecting Capital against drawdown)\n\n"
                f"📊 *Probability Reference:*\n"
                f"• *Colour Split:* {payload.color_distribution}\n"
                f"• *Ensemble Confidence:* {payload.confidence}\n"
                f"• *Entropy Score:* {payload.entropy_score}\n\n"
                f"🛡️ _Bets paused until statistical edge recovers · WinGo Analytics Risk Engine_"
            )
        elif payload.is_sniper:
            return (
                f"🎯 *WINGO HIGH-CONVICTION SNIPER CALL*\n\n"
                f"• *Target Period:* `{payload.period_id}`\n"
                f"• *Primary Number:* *#{payload.predicted_digit}* (Prob: *{payload.digit_prob}*)\n"
                f"• *Predicted Colour:* *{payload.predicted_color}* (Prob: *{payload.color_prob}*)\n"
                f"• *Primary Size:* *{payload.direction}* (Prob: *{payload.size_prob}*)\n"
                f"• *Top-3 Digits:* `{payload.top3_digits}`\n\n"
                f"📊 *Probability Reference:*\n"
                f"• *Colour Split:* {payload.color_distribution}\n"
                f"• *Ensemble Confidence:* {payload.confidence}\n"
                f"• *Model Consensus:* {payload.consensus_ratio} Models Unanimous\n"
                f"• *Conformal PAC:* {payload.conformal_guarantee}\n"
                f"• *Regime Entropy:* {payload.entropy_score}\n\n"
                f"💰 *Execution Directive:*\n"
                f"• *Primary Stake:* `{payload.recommended_stake}`\n"
                f"• *Dual-Leg Hedge:* `{payload.dual_leg_hedge}`\n\n"
                f"⚡ _Dispatched via WinGo Analytics Live GPU Engine_"
            )
        else:
            return (
                f"⚡ *WINGO LIVE DRAW PREDICTION*\n\n"
                f"• *Target Period:* `{payload.period_id}`\n"
                f"• *Primary Number:* *#{payload.predicted_digit}* (Prob: *{payload.digit_prob}*)\n"
                f"• *Predicted Colour:* *{payload.predicted_color}* (Prob: *{payload.color_prob}*)\n"
                f"• *Primary Size:* *{payload.direction}* (Prob: *{payload.size_prob}*)\n"
                f"• *Top-3 Digits:* `{payload.top3_digits}`\n\n"
                f"📊 *Probability Reference:*\n"
                f"• *Colour Split:* {payload.color_distribution}\n"
                f"• *Ensemble Confidence:* {payload.confidence}\n"
                f"• *Model Consensus:* {payload.consensus_ratio} Models\n"
                f"• *Conformal PAC:* {payload.conformal_guarantee}\n"
                f"• *Suggested Stake:* `{payload.recommended_stake}`\n\n"
                f"🔄 _Live Stream · WinGo Analytics Continuous Mode_"
            )

    def dispatch_telegram(self, text: str, target_chat: Optional[str] = None) -> Tuple[bool, str]:
        """Transmit message directly to Telegram channel or chat via Bot API."""
        chat_dest = target_chat or self.chat_id
        if not self.bot_token or not chat_dest:
            return False, "Missing Telegram bot_token or chat_id"

        url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
        payload = {
            "chat_id": chat_dest,
            "text": text,
            "parse_mode": "Markdown",
            "disable_web_page_preview": True,
        }

        # Ultra-fast dispatch with persistent keep-alive client and fallback
        client = _get_http_client()
        for attempt in range(2):
            try:
                if client is not None:
                    resp = client.post(url, json=payload)
                else:
                    import httpx
                    with httpx.Client(timeout=4.0) as fresh_client:
                        resp = fresh_client.post(url, json=payload)

                if resp.status_code == 200:
                    return True, f"Alert sent successfully to Telegram ({chat_dest})!"
                return False, f"Telegram API error {resp.status_code}: {resp.text}"
            except Exception as e:
                if attempt == 1:
                    return False, f"Network exception reaching Telegram API ({chat_dest}): {e}"
        return False, "Dispatch aborted"

    def send_test_alert(self) -> Tuple[bool, str]:
        """Dispatch a verified test ping with Number, Colour, and Probability."""
        test_payload = SniperAlertPayload(
            period_id="TEST_VERIFICATION_PERIOD",
            direction="BIG",
            consensus_ratio="24 / 24",
            conformal_guarantee="90% PAC Singleton Coverage",
            confidence="88.5%",
            entropy_score="0.22",
            recommended_stake="1.0u",
            size_prob="62.4%",
            predicted_color="Green",
            color_prob="58.2%",
            color_distribution="Green: 58.2% · Red: 32.8% · Violet: 9.0%",
            predicted_digit="7",
            digit_prob="31.4%",
            top3_digits="#7 (31.4%), #8 (22.1%), #3 (14.5%)",
            dual_leg_hedge="Color Hedge (1.0u) + Triplet (0.5u)",
            is_sniper=True,
        )
        msg = (
            "🔔 *WINGO LIVE TELEGRAM SYSTEM ONLINE*\n\n"
            "Your WinGo Analytics continuous Telegram broadcast is connected and active!\n\n"
            + self.format_message(test_payload)
        )
        all_targets = []
        if self.chat_id:
            all_targets.append(self.chat_id)
        for extra in self.extra_chats:
            if extra and extra not in all_targets:
                all_targets.append(extra)

        results = []
        any_success = False

        if all_targets:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(2, len(all_targets))) as executor:
                future_to_target = {executor.submit(self.dispatch_telegram, msg, t): t for t in all_targets}
                for fut in concurrent.futures.as_completed(future_to_target):
                    t = future_to_target[fut]
                    try:
                        ok, res_txt = fut.result()
                        results.append(f"{t}: {'OK' if ok else res_txt}")
                        if ok:
                            any_success = True
                    except Exception as exc:
                        results.append(f"{t}: {exc}")

        return any_success, " | ".join(results)

    def dispatch(self, payload: SniperAlertPayload) -> bool:
        """Transmit message in parallel to all configured Telegram channels and webhooks if enabled."""
        if not self.is_enabled():
            logger.info("Live Telegram broadcast is toggled OFF; suppressing alert for period %s", payload.period_id)
            return False

        # Check mode filtering
        mode = self.get_mode()
        if mode == "sniper_only" and not payload.is_sniper:
            logger.info("Mode is sniper_only; skipping non-sniper draw %s", payload.period_id)
            return False

        msg = self.format_message(payload)
        try:
            logger.info("Alert Formatted for period %s:\n%s", payload.period_id, msg)
        except Exception:
            logger.info("Alert Formatted for period %s (logged safely)", payload.period_id)

        sent = False
        all_targets = []
        if self.chat_id:
            all_targets.append(self.chat_id)
        for extra in self.extra_chats:
            if extra and extra not in all_targets:
                all_targets.append(extra)

        # 1. Parallel Telegram direct bot dispatch to all targets (<200ms total)
        if self.bot_token and all_targets:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(2, len(all_targets))) as executor:
                futures = {executor.submit(self.dispatch_telegram, msg, target): target for target in all_targets}
                for fut in concurrent.futures.as_completed(futures):
                    target = futures[fut]
                    try:
                        ok, err = fut.result()
                        if ok:
                            sent = True
                        else:
                            logger.warning("Telegram dispatch to %s warning: %s", target, err)
                    except Exception as e:
                        logger.warning("Telegram dispatch to %s exception: %s", target, e)

        # 2. Try generic Webhook dispatch (with SSRF guard)
        if self.webhook_url:
            from operations.notifications import validate_external_url

            if not validate_external_url(self.webhook_url, allow_localhost=True):
                logger.warning("Blocked unsafe webhook URL target.")
            else:
                try:
                    client = _get_http_client()
                    if client is not None:
                        resp = client.post(self.webhook_url, json={"text": msg, "content": msg})
                    else:
                        import httpx
                        with httpx.Client(timeout=3.0) as fresh_c:
                            resp = fresh_c.post(self.webhook_url, json={"text": msg, "content": msg})
                    if resp.status_code in {200, 204}:
                        sent = True
                except Exception as e:
                    logger.warning("Webhook dispatch warning: %s", e)

        # Dry-run logging fallback if neither is configured
        if not self.bot_token and not self.webhook_url:
            return True

        if sent:
            self.set_last_dispatched_period(payload.period_id)

        return sent
