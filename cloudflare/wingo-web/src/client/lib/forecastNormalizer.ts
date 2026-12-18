export interface RawHorizonRow {
	horizon_label?: string;
	step?: number;
	period?: string;
	predicted_digit?: number;
	predicted_size?: string;
	big_small?: string;
	predicted_color?: string;
	color?: string;
	predicted_size_prob?: number;
	big_prob?: number;
	small_prob?: number;
	confidence?: number;
	kelly_staking?: { recommended_stake_units?: number };
	recommended_stake?: string;
}

export interface ForecastProvenance {
	source?: string;
	engine?: string;
	cuda_available?: boolean;
	degraded?: boolean;
	degraded_reason?: string;
	generated_at_ist?: string;
}

export interface RawRegimeInfo {
	regime?: string;
	active_regime?: string;
	p_momentum?: number;
	p_alternation?: number;
	p_diffusion?: number;
	regime_probs?: {
		momentum?: number;
		alternation?: number;
		diffusion?: number;
	};
}

export interface RawHedgeInfo {
	strategy_headline?: string;
	summary?: string;
	status?: string;
	primary_stake_inr?: number;
	total_hedged_outlay_inr?: number;
}

interface RawForecastBody {
	next_1?: RawHorizonRow;
	predictions?: RawHorizonRow[];
	horizon?: RawHorizonRow[];
	regime_info?: RawRegimeInfo;
	regime?: RawRegimeInfo;
	circuit_breaker?: { is_tripped?: boolean; reason?: string };
	sniper_optimization?: {
		status?: string;
		recommended_stake?: string;
		dual_leg_hedge?: RawHedgeInfo;
	};
	dual_leg_hedge?: RawHedgeInfo;
	hedging?: RawHedgeInfo;
	provenance?: ForecastProvenance;
}

export interface RawForecastPayload extends RawForecastBody {
	forecast?: RawForecastBody;
}

export interface NormalizedHorizonRow {
	horizonLabel: string;
	period: string;
	predictedDigit: number | null;
	sizeLabel: string;
	colorLabel: string;
	confidenceVal: number | null;
}

export interface NormalizedProvenance {
	source: string;
	engine: string;
	cudaAvailable: boolean;
	degraded: boolean;
	degradedReason: string | null;
	generatedAtIst: string | null;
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
	provenance: NormalizedProvenance | null;
}

function formatHedgeFallback(hedge: RawHedgeInfo | undefined): string | null {
	if (!hedge) return null;
	if (hedge.strategy_headline) return hedge.strategy_headline;
	if (hedge.summary) return hedge.summary;
	if (typeof hedge.total_hedged_outlay_inr === "number") {
		const statusPrefix = hedge.status ? `${hedge.status} · ` : "";
		return `${statusPrefix}Outlay ₹${hedge.total_hedged_outlay_inr.toFixed(0)}`;
	}
	return hedge.status || null;
}

export function normalizeForecastSnapshot(raw: RawForecastPayload | null | undefined): NormalizedForecastSnapshot {
	const fc: RawForecastBody = raw?.forecast ?? raw ?? {};
	const rawRows = Array.isArray(fc.predictions)
		? fc.predictions
		: Array.isArray(fc.horizon)
			? fc.horizon
			: [];
	const horizons: NormalizedHorizonRow[] = rawRows.map((h, i) => {
		const sizeLabel = h.predicted_size || h.big_small || "-";
		const colorLabel = h.predicted_color || h.color || "-";
		const rawConf =
			typeof h.predicted_size_prob === "number"
				? h.predicted_size_prob
				: typeof h.confidence === "number"
					? h.confidence
					: typeof h.big_prob === "number" && typeof h.small_prob === "number"
						? Math.max(h.big_prob, h.small_prob)
						: null;
		const horizonLabel =
			h.horizon_label || (typeof h.step === "number" ? `NEXT-${h.step}` : `NEXT-${i + 1}`);
		return {
			horizonLabel,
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
		formatHedgeFallback(fc.sniper_optimization?.dual_leg_hedge) ||
		formatHedgeFallback(fc.dual_leg_hedge) ||
		formatHedgeFallback(fc.hedging) ||
		"Calculated on live sniper lock";

	const rawReg = fc.regime_info ?? fc.regime;
	const reg = rawReg
		? {
				regime: rawReg.regime || rawReg.active_regime || "DIFFUSION",
				p_momentum: rawReg.p_momentum ?? rawReg.regime_probs?.momentum ?? 0.33,
				p_alternation: rawReg.p_alternation ?? rawReg.regime_probs?.alternation ?? 0.33,
				p_diffusion: rawReg.p_diffusion ?? rawReg.regime_probs?.diffusion ?? 0.34,
			}
		: null;

	const cb = fc.circuit_breaker
		? {
				is_tripped: Boolean(fc.circuit_breaker.is_tripped),
				reason: fc.circuit_breaker.reason || "Circuit breaker active",
			}
		: null;

	const rawProv = fc.provenance ?? raw?.provenance;
	const provenance: NormalizedProvenance | null = rawProv
		? {
				source: rawProv.source || "unknown",
				engine: rawProv.engine || "unknown",
				cudaAvailable: Boolean(rawProv.cuda_available),
				degraded: Boolean(rawProv.degraded),
				degradedReason: rawProv.degraded_reason || null,
				generatedAtIst: rawProv.generated_at_ist || null,
			}
		: null;

	return {
		horizons,
		regimeInfo: reg,
		circuitBreaker: cb,
		stakeDirective,
		hedgeHeadline,
		provenance,
	};
}
