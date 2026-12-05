from ml.sniper_gate import SniperParetoGate

def test_circuit_breaker_loss_streak():
    # 4 consecutive losses
    audits = [
        {"size_hit": True, "unit_pnl": 0.96},
        {"size_hit": True, "unit_pnl": 0.96},
        {"size_hit": False, "unit_pnl": -1.0},
        {"size_hit": False, "unit_pnl": -1.0},
        {"size_hit": False, "unit_pnl": -1.0},
        {"size_hit": False, "unit_pnl": -1.0},
    ]
    is_tripped, reason = SniperParetoGate.evaluate_circuit_breaker(audits)
    assert is_tripped is True
    assert "Consecutive loss streak of 4" in reason

    gate = SniperParetoGate()
    res = gate.evaluate(
        consensus_ratio=0.95,
        conformal_set_size=1,
        entropy_score=0.20,
        predicted_side="Big",
        model_confidence=0.75,
        recent_audits=audits,
    )
    assert res.is_sniper_active is False
    assert res.conviction_tier == "STANDBY"
    assert res.recommended_action == "CAPITAL_PRESERVED"
    assert "CAPITAL PRESERVED" in res.reasons[0]

def test_circuit_breaker_low_win_rate():
    # 15 rounds with max loss streak of 2, but only 3 wins (20% win rate < 45%)
    audits = [
        {"size_hit": False, "unit_pnl": -1.0},
        {"size_hit": False, "unit_pnl": -1.0},
        {"size_hit": True, "unit_pnl": 0.96},
        {"size_hit": False, "unit_pnl": -1.0},
        {"size_hit": False, "unit_pnl": -1.0},
        {"size_hit": True, "unit_pnl": 0.96},
        {"size_hit": False, "unit_pnl": -1.0},
        {"size_hit": False, "unit_pnl": -1.0},
        {"size_hit": True, "unit_pnl": 0.96},
        {"size_hit": False, "unit_pnl": -1.0},
        {"size_hit": False, "unit_pnl": -1.0},
        {"size_hit": False, "unit_pnl": -1.0},
    ]
    # Here streak is 3 (so streak check doesn't trip >=4), but win rate is 3/12 = 25% < 45%
    is_tripped, reason = SniperParetoGate.evaluate_circuit_breaker(audits)
    assert is_tripped is True
    assert "below 45.0% threshold" in reason

def test_circuit_breaker_normal_operation():
    # Healthy 60% win rate
    audits = [
        {"size_hit": True, "unit_pnl": 0.96},
        {"size_hit": False, "unit_pnl": -1.0},
        {"size_hit": True, "unit_pnl": 0.96},
        {"size_hit": True, "unit_pnl": 0.96},
        {"size_hit": True, "unit_pnl": 0.96},
        {"size_hit": False, "unit_pnl": -1.0},
        {"size_hit": True, "unit_pnl": 0.96},
        {"size_hit": True, "unit_pnl": 0.96},
        {"size_hit": False, "unit_pnl": -1.0},
        {"size_hit": True, "unit_pnl": 0.96},
    ]
    is_tripped, _ = SniperParetoGate.evaluate_circuit_breaker(audits)
    assert is_tripped is False

    gate = SniperParetoGate()
    res = gate.evaluate(
        consensus_ratio=0.90,
        conformal_set_size=1,
        entropy_score=0.30,
        predicted_side="Big",
        model_confidence=0.70,
        recent_audits=audits,
    )
    assert res.is_sniper_active is True
    assert res.recommended_action == "BET_BIG"

def test_circuit_breaker_newest_first_with_periods():
    # Newest-first records from scorecard.get_audit_records()
    audits = [
        {"period": "20261117100052084", "size_hit": False, "unit_pnl": -1.0},
        {"period": "20261117100052083", "size_hit": False, "unit_pnl": -1.0},
        {"period": "20261117100052082", "size_hit": False, "unit_pnl": -1.0},
        {"period": "20261117100052081", "size_hit": False, "unit_pnl": -1.0},
        {"period": "20261117100052080", "size_hit": True, "unit_pnl": 0.96},
        {"period": "20261117100052079", "size_hit": True, "unit_pnl": 0.96},
    ]
    is_tripped, reason = SniperParetoGate.evaluate_circuit_breaker(audits)
    assert is_tripped is True
    assert "Consecutive loss streak of 4" in reason

def test_circuit_breaker_filters_abstained_rounds():
    # 5 winning bets interspersed with 10 abstained rounds (0 unit_pnl)
    audits = [
        {"period": f"202611171000520{i:02d}", "size_hit": None, "unit_pnl": 0.0}
        for i in range(10)
    ] + [
        {"period": f"202611171000520{i:02d}", "size_hit": True, "unit_pnl": 0.96}
        for i in range(10, 16)
    ]
    is_tripped, _ = SniperParetoGate.evaluate_circuit_breaker(audits)
    # The 6 executed bets are 100% wins -> circuit breaker must NOT trip
    assert is_tripped is False
