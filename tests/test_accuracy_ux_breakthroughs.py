"""Unit tests for Accuracy & UX Breakthroughs:
- PPM Variable-Order Suffix Tree Mining
- Sniper Pareto Gate (Selective Abstention)
- Autonomous Paper Trading Engine
- Alert Dispatcher
"""

from analytics.ppm_suffix_tree import PPMSuffixTree
from ml.sniper_gate import SniperParetoGate
from services.paper_trader import PaperTradingEngine
from services.alert_dispatcher import AlertDispatcher, SniperAlertPayload


def test_ppm_suffix_tree_prediction():
    """Verify PPM Suffix Tree discovers repeating n-gram sequences."""
    tree = PPMSuffixTree(max_order=5)

    # Sequence with strong repeating pattern: [0, 1, 0, 1, 0, 1, ...]
    train_seq = [0, 1] * 50
    tree.fit(train_seq)

    # After observing [..., 0], next should be 1 with high probability
    dist = tree.predict_proba([0, 1, 0])
    assert 1 in dist
    assert dist[1] > 0.85

    # After observing [..., 1], next should be 0 with high probability
    dist_after_1 = tree.predict_proba([1, 0, 1])
    assert 0 in dist_after_1
    assert dist_after_1[0] > 0.85


def test_sniper_pareto_gate_abstains_on_noise():
    """Verify Sniper Pareto Gate passes high-entropy or split-consensus rounds."""
    gate = SniperParetoGate(min_consensus=0.80, max_entropy=0.40)

    # Noisy round: 13 of 24 models (54%), high entropy (0.75)
    noisy_result = gate.evaluate(
        consensus_ratio=13 / 24,
        conformal_set_size=2,
        entropy_score=0.75,
        predicted_side="Big",
        model_confidence=0.54,
    )
    assert noisy_result.is_sniper_active is False
    assert noisy_result.conviction_tier == "PASS"
    assert "ABSTAIN" in noisy_result.recommended_action


def test_sniper_pareto_gate_triggers_on_high_conviction():
    """Verify Sniper Pareto Gate triggers active trade on unanimous low-entropy rounds."""
    gate = SniperParetoGate(min_consensus=0.80, max_entropy=0.40)

    # High-conviction round: 22 of 24 models (91.7%), conformal set {Big}, low entropy (0.22)
    sniper_result = gate.evaluate(
        consensus_ratio=22 / 24,
        conformal_set_size=1,
        entropy_score=0.22,
        predicted_side="Big",
        model_confidence=0.88,
    )
    assert sniper_result.is_sniper_active is True
    assert sniper_result.conviction_tier in {"HIGH", "ULTRA"}
    assert sniper_result.recommended_action == "BET_BIG"
    assert sniper_result.edge_advantage > 0.15


def test_paper_trading_engine_lifecycle(tmp_path):
    """Verify paper trading balance updates, PnL tracking, and drawdown recording."""
    test_ledger = tmp_path / "paper_ledger.json"
    engine = PaperTradingEngine(initial_balance=10000.0, unit_size=10.0, ledger_path=test_ledger)
    assert engine.balance == 10000.0

    # Settle a winning trade: bet 2.0 units (20.0) on Big, multiplier 1.96x -> payout 39.2 (profit 19.2)
    rec1 = engine.settle_round(
        period_id="20261117001",
        action="BET_BIG",
        units=2.0,
        actual_side="Big",
        actual_number=8,
    )
    assert rec1.outcome == "WIN"
    assert engine.balance > 10000.0
    assert engine.total_trades == 1
    assert engine.win_rate == 1.0

    # Settle a losing trade
    rec2 = engine.settle_round(
        period_id="20261117002",
        action="BET_BIG",
        units=2.0,
        actual_side="Small",
        actual_number=2,
    )
    assert rec2.outcome == "LOSS"
    assert engine.total_trades == 2
    assert engine.win_rate == 0.5


def test_alert_dispatcher_format():
    """Verify alert payload generation includes number, colour, and probability."""
    dispatcher = AlertDispatcher(webhook_url=None)
    payload = SniperAlertPayload(
        period_id="2026111752490",
        direction="BIG",
        consensus_ratio="21 / 24",
        conformal_guarantee="90% PAC Coverage",
        confidence="84.2%",
        entropy_score="0.28",
        recommended_stake="2.5u",
        predicted_digit="7",
        digit_prob="28.5%",
        predicted_color="Green",
        color_prob="55.0%",
        size_prob="62.0%",
        is_sniper=True,
    )
    msg = dispatcher.format_message(payload)
    assert "2026111752490" in msg
    assert "BIG" in msg
    assert "#7" in msg
    assert "Green" in msg
    assert "28.5%" in msg
    assert "55.0%" in msg
    assert "84.2%" in msg

    # Continuous live draw format
    payload_cont = SniperAlertPayload(
        period_id="2026111752491",
        direction="SMALL",
        consensus_ratio="16 / 24",
        conformal_guarantee="90% PAC Coverage",
        confidence="68.0%",
        entropy_score="0.45",
        recommended_stake="1.0u",
        predicted_digit="2",
        digit_prob="22.0%",
        predicted_color="Red",
        color_prob="52.0%",
        size_prob="58.0%",
        is_sniper=False,
    )
    msg_cont = dispatcher.format_message(payload_cont)
    assert "LIVE DRAW PREDICTION" in msg_cont
    assert "2026111752491" in msg_cont
    assert "SMALL" in msg_cont
    assert "#2" in msg_cont
    assert "Red" in msg_cont
    assert "22.0%" in msg_cont
    assert "52.0%" in msg_cont


def test_alert_dispatcher_toggle_and_mode_controls(tmp_path, monkeypatch):
    """Verify Live Telegram toggle ON/OFF and mode switching with state persistence."""
    test_cfg = tmp_path / "test_notifications.json"
    import services.alert_dispatcher as ad
    monkeypatch.setattr(ad, "CONFIG_PATH", test_cfg)

    dispatcher = ad.AlertDispatcher(bot_token="", chat_id="")
    # Default is enabled
    assert dispatcher.is_enabled() is True

    # Toggle OFF
    dispatcher.set_enabled(False)
    assert dispatcher.is_enabled() is False

    # Toggle ON
    dispatcher.set_enabled(True)
    assert dispatcher.is_enabled() is True

    # Mode switching
    dispatcher.set_mode("continuous")
    assert dispatcher.get_mode() == "continuous"
    dispatcher.set_mode("sniper_only")
    assert dispatcher.get_mode() == "sniper_only"

    # Deduplication tracking
    dispatcher.set_last_dispatched_period("2026111799999")
    assert dispatcher.get_last_dispatched_period() == "2026111799999"


def test_alert_dispatcher_filtering_logic(tmp_path, monkeypatch):
    """Verify live alert filtering based on enabled switch and broadcast mode."""
    test_cfg = tmp_path / "test_notifications_filter.json"
    import services.alert_dispatcher as ad
    monkeypatch.setattr(ad, "CONFIG_PATH", test_cfg)

    disp = ad.AlertDispatcher(bot_token=None, webhook_url=None)
    sniper_pl = SniperAlertPayload(
        period_id="2026111710001",
        direction="BIG",
        consensus_ratio="22/24",
        conformal_guarantee="90% PAC",
        confidence="85%",
        entropy_score="0.25",
        recommended_stake="2.0u",
        is_sniper=True,
    )
    normal_pl = SniperAlertPayload(
        period_id="2026111710002",
        direction="SMALL",
        consensus_ratio="14/24",
        conformal_guarantee="90% PAC",
        confidence="60%",
        entropy_score="0.55",
        recommended_stake="1.0u",
        is_sniper=False,
    )

    # 1. When toggled OFF: both return False
    disp.set_enabled(False)
    assert disp.dispatch(sniper_pl) is False
    assert disp.dispatch(normal_pl) is False

    # 2. When toggled ON with continuous mode: both succeed (dry-run True)
    disp.set_enabled(True)
    disp.set_mode("continuous")
    assert disp.dispatch(sniper_pl) is True
    assert disp.dispatch(normal_pl) is True

    # 3. When toggled ON with sniper_only mode: sniper succeeds, normal returns False
    disp.set_mode("sniper_only")
    assert disp.dispatch(sniper_pl) is True
    assert disp.dispatch(normal_pl) is False

