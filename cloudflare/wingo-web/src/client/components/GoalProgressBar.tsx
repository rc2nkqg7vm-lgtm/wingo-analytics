import { computeGoalGradientPct } from "./goalGradient.ts";

export { computeGoalGradientPct };

interface GoalProgressBarProps {
	valuePct: number;
	anchorPct?: number;
	label: string;
	detail?: string;
}

export function GoalProgressBar({
	valuePct,
	anchorPct = 22,
	label,
	detail,
}: GoalProgressBarProps) {
	const pct = computeGoalGradientPct(valuePct, anchorPct);
	return (
		<div className="wg-progress-wrap">
			<div className="wg-progress-head">
				<span>{label}</span>
				<span>{pct}%</span>
			</div>
			<div
				className="wg-progress-track"
				role="progressbar"
				aria-label={label}
				aria-valuemin={0}
				aria-valuemax={100}
				aria-valuenow={pct}
			>
				<div className="wg-progress-fill" style={{ width: `${pct}%` }} />
			</div>
			{detail && <p className="wg-sub" style={{ marginTop: 4 }}>{detail}</p>}
		</div>
	);
}
