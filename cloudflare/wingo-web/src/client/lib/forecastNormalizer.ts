export interface RawHorizonRow {
	horizon_label?: string;
	period?: string;
	predicted_digit?: number;
	predicted_size?: string;
	big_small?: string;
	predicted_color?: string;
	color?: string;
	predicted_size_prob?: number;
	confidence?: number;
	kelly_staking?: { recommended_stake_units?: number };
	recommended_stake?: string;
}

export interface RawForecastPayload {
	forecast?: {
		next_1?: RawHorizonRow;
		predictions?: RawHorizonRow[];
		regime_info?: {
			regime?: string;
			p_momentum?: number;
			p_alternation?: number;
			p_diffusion?: number;
		};
		circuit_breaker?: { is_tripped?: boolean; reason?: string };
		sniper_optimization?: {
			status?: string;
			recommended_stake?: string;
			dual_leg_hedge?: { strategy_headline?: string; summary?: string };
		};
		dual_leg_hedge?: { strategy_headline?: string; summary?: string };
	};
	next_1?: RawHorizonRow;
	predictions?: RawHorizonRow[];
	regime_info?: {
		regime?: string;
		p_momentum?: number;
		p_alternation?: number;
		p_diffusion?: number;
	};
	circuit_breaker?: { is_tripped?: boolean; reason?: string };
	sniper_optimization?: {
		status?: string;
		recommended_stake?: string;
		dual_leg_hedge?: { strategy_headline?: string; summary?: string };
	};
	dual_leg_hedge?: { strategy_headline?: string; summary?: string };
}

export interface NormalizedHorizonRow {
	horizonLabel: string;
	period: string;
	predictedDigit: number | null;
	sizeLabel: string;
	colorLabel: string;
	confidenceVal: number | null;
}

export interface NormalizedForecastSnapshot {
	horizons: NormalizedHorizonRow[];
	regimeInfo: {
		regime: string;
		p_momentum: number;
		p_alternation: number;
		p_diffusion: number;
	} | null;
	circuitBreaker: { is_tripped: boolean; reason: string } | null;
	stakeDirective: string;
	hedgeHeadline: string;
}

export function normalizeForecastSnapshot(raw: RawForecastPayload | null | undefined): NormalizedForecastSnapshot {
	const fc = raw?.forecast ?? raw ?? {};
	const rows = Array.isArray(fc.predictions) ? fc.predictions : [];
	const horizons: NormalizedHorizonRow[] = rows.map((h, i) => {
		const sizeLabel = h.predicted_size || h.big_small || "-";
		const colorLabel = h.predicted_color || h.color || "-";
		const rawConf =
			typeof h.predicted_size_prob === "number"
				? h.predicted_size_prob
				: typeof h.confidence === "number"
					? h.confidence
					: null;
		return {
			horizonLabel: h.horizon_label || `NEXT-${i + 1}`,
			period: h.period || "-",
			predictedDigit: typeof h.predicted_digit === "number" ? h.predicted_digit : null,
			sizeLabel,
			colorLabel,
			confidenceVal: rawConf,
		};
	});

	const next1 = fc.next_1;
	const stakeUnits = next1?.kelly_staking?.recommended_stake_units;
	const stakeDirective =
		fc.sniper_optimization?.recommended_stake ||
		next1?.recommended_stake ||
		(typeof stakeUnits === "number" ? `${stakeUnits}u` : "Standby");

	const hedgeHeadline =
		fc.sniper_optimization?.dual_leg_hedge?.strategy_headline ||
		fc.sniper_optimization?.dual_leg_hedge?.summary ||
		fc.dual_leg_hedge?.strategy_headline ||
		fc.dual_leg_hedge?.summary ||
		"Calculated on live sniper lock";

	const reg = fc.regime_info
		? {
				regime: fc.regime_info.regime || "DIFFUSION",
				p_momentum: fc.regime_info.p_momentum ?? 0.33,
				p_alternation: fc.regime_info.p_alternation ?? 0.33,
				p_diffusion: fc.regime_info.p_diffusion ?? 0.34,
			}
		: null;

	const cb = fc.circuit_breaker
		? {
				is_tripped: Boolean(fc.circuit_breaker.is_tripped),
				reason: fc.circuit_breaker.reason || "Circuit breaker active",
			}
		: null;

	return {
		horizons,
		regimeInfo: reg,
		circuitBreaker: cb,
		stakeDirective,
		hedgeHeadline,
	};
}
