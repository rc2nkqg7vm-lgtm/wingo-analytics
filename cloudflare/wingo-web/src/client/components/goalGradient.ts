export function computeGoalGradientPct(rawPct: number, anchorPct = 22): number {
	const safeAnchor = Math.max(0, Math.min(95, anchorPct));
	const clamped = Number.isFinite(rawPct) ? Math.max(0, Math.min(100, rawPct)) : 0;
	return Math.round(safeAnchor + ((100 - safeAnchor) * clamped) / 100);
}
