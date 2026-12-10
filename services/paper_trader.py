"""Autonomous Paper Trading Engine with Real-Time Equity Tracking.

Simulates automated portfolio execution of Sniper calls without risking capital,
tracking Sharpe ratio, maximum drawdown, and empirical win-rate curves.
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger("wingo_paper_trader")
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LEDGER_PATH = _PROJECT_ROOT / "data" / "paper_trading_ledger.json"
LEDGER_PATH = DEFAULT_LEDGER_PATH


@dataclass
class PaperTradeRecord:
    """Record of a simulated trading round."""
    period_id: str
    timestamp: str
    action: str  # "BET_BIG", "BET_SMALL", "PASS"
    units: float
    stake_amount: float
    outcome: str  # "WIN", "LOSS", "PASS"
    profit: float
    running_balance: float
    actual_side: Optional[str] = None
    actual_number: Optional[int] = None


class PaperTradingEngine:
    """Paper trading portfolio manager."""

    _instance: Optional[PaperTradingEngine] = None
    _lock = threading.Lock()

    @classmethod
    def get_instance(cls, initial_balance: float = 10000.0, unit_size: float = 10.0) -> PaperTradingEngine:
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls(initial_balance=initial_balance, unit_size=unit_size)
            return cls._instance

    def __init__(
        self,
        initial_balance: float = 10000.0,
        unit_size: float = 10.0,
        ledger_path: Optional[Path] = None,
    ) -> None:
        self.initial_balance = float(initial_balance)
        self.balance = float(initial_balance)
        self.unit_size = float(unit_size)
        self.ledger_path = Path(ledger_path) if ledger_path is not None else LEDGER_PATH

        self._rw_lock = threading.RLock()
        self.trades: List[PaperTradeRecord] = []
        self._settled_periods: set[str] = set()
        self.max_balance = float(initial_balance)
        self.max_drawdown = 0.0
        self.wins = 0
        self.losses = 0
        self.current_streak = 0
        self.max_win_streak = 0

        self._load_ledger()

    @property
    def total_trades(self) -> int:
        with self._rw_lock:
            return self.wins + self.losses

    @property
    def win_rate(self) -> float:
        with self._rw_lock:
            tot = self.wins + self.losses
            return self.wins / tot if tot > 0 else 0.0

    def settle_round(
        self,
        period_id: str,
        action: str,
        units: float,
        actual_side: str,
        actual_number: Optional[int] = None,
    ) -> PaperTradeRecord:
        """Settle a simulated round idempotently based on the executed action and true ground truth."""
        now_str = datetime.now(timezone.utc).isoformat()
        p_key = str(period_id).strip()

        with self._rw_lock:
            if p_key and p_key in self._settled_periods:
                for existing in reversed(self.trades):
                    if existing.period_id == p_key:
                        return existing

            if not action.startswith("BET_") or units <= 0:
                rec = PaperTradeRecord(
                    period_id=p_key,
                    timestamp=now_str,
                    action="PASS",
                    units=0.0,
                    stake_amount=0.0,
                    outcome="PASS",
                    profit=0.0,
                    running_balance=self.balance,
                    actual_side=actual_side,
                    actual_number=actual_number,
                )
                if p_key:
                    self._settled_periods.add(p_key)
                self.trades.append(rec)
                if len(self.trades) > 500:
                    self.trades = self.trades[-500:]
                self._save_ledger()
                return rec

            stake = units * self.unit_size
            bet_side = action.replace("BET_", "").capitalize()
            is_win = (bet_side == actual_side.capitalize())

            if is_win:
                # 1.96x effective payout after 2% commission (profit = 0.96 * stake)
                profit = stake * 0.96
                outcome = "WIN"
                self.wins += 1
                self.current_streak = max(1, self.current_streak + 1)
                self.max_win_streak = max(self.max_win_streak, self.current_streak)
            else:
                profit = -stake
                outcome = "LOSS"
                self.losses += 1
                self.current_streak = min(-1, self.current_streak - 1)

            self.balance += profit
            self.max_balance = max(self.max_balance, self.balance)
            drawdown = (self.max_balance - self.balance) / self.max_balance if self.max_balance > 0 else 0.0
            self.max_drawdown = max(self.max_drawdown, drawdown)

            rec = PaperTradeRecord(
                period_id=p_key,
                timestamp=now_str,
                action=action,
                units=units,
                stake_amount=stake,
                outcome=outcome,
                profit=profit,
                running_balance=self.balance,
                actual_side=actual_side,
                actual_number=actual_number,
            )
            if p_key:
                self._settled_periods.add(p_key)
                if len(self._settled_periods) > 2000:
                    self._settled_periods = set(t.period_id for t in self.trades[-500:] if t.outcome != "PASS")
                    self._settled_periods.add(p_key)
            self.trades.append(rec)
            if len(self.trades) > 500:
                self.trades = self.trades[-500:]
            self._save_ledger()
            return rec

    def _save_ledger(self) -> None:
        try:
            self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "initial_balance": self.initial_balance,
                "current_balance": self.balance,
                "max_balance": self.max_balance,
                "max_drawdown": self.max_drawdown,
                "wins": self.wins,
                "losses": self.losses,
                "current_streak": self.current_streak,
                "max_win_streak": self.max_win_streak,
                "win_rate": self.win_rate,
                "recent_trades": [asdict(t) for t in self.trades[-100:]],
            }
            import os

            tmp = self.ledger_path.with_name(f"{self.ledger_path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.ledger_path)
        except Exception as e:
            logger.warning("Failed to save paper trading ledger: %s", e)

    def _load_ledger(self) -> None:
        if not self.ledger_path.exists():
            return
        try:
            with open(self.ledger_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.balance = float(data.get("current_balance", self.initial_balance))
            self.max_balance = float(data.get("max_balance", max(self.initial_balance, self.balance)))
            self.max_drawdown = float(data.get("max_drawdown", 0.0))
            self.wins = int(data.get("wins", 0))
            self.losses = int(data.get("losses", 0))
            self.current_streak = int(data.get("current_streak", 0))
            self.max_win_streak = int(data.get("max_win_streak", 0))
            recent = data.get("recent_trades") or []
            if isinstance(recent, list):
                self.trades = [PaperTradeRecord(**t) for t in recent if isinstance(t, dict)]
                self._settled_periods = {t.period_id for t in self.trades if t.outcome != "PASS" and t.period_id}
        except Exception as e:
            logger.warning("Failed to load paper trading ledger: %s", e)
