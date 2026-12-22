interface CountdownRingProps {
	countdownS: number;
	totalS?: number;
	phase?: string;
}

export function CountdownRing({ countdownS, totalS = 30, phase = "OPEN" }: CountdownRingProps) {
	const clamped = Math.max(0, Math.min(totalS, countdownS));
	const size = 64;
	const stroke = 5;
	const radius = (size - stroke) / 2;
	const circumference = 2 * Math.PI * radius;
	const progress = totalS > 0 ? (totalS - clamped) / totalS : 0;
	const dashOffset = circumference * (1 - Math.max(0.06, progress));

	const upperPhase = phase.toUpperCase();
	const state =
		clamped <= 0 || upperPhase.includes("SETTL")
			? "settling"
			: clamped <= 6 || upperPhase.includes("LOCK")
				? "locking"
				: "open";

	return (
		<div
			className={`wg-ring wg-ring-${state}`}
			role="timer"
			aria-live="off"
			aria-label={`${clamped} seconds remaining, phase ${phase}`}
		>
			<svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} aria-hidden="true">
				<circle
					className="wg-ring-track"
					cx={size / 2}
					cy={size / 2}
					r={radius}
					strokeWidth={stroke}
				/>
				<circle
					className="wg-ring-fill"
					cx={size / 2}
					cy={size / 2}
					r={radius}
					strokeWidth={stroke}
					strokeDasharray={circumference}
					strokeDashoffset={dashOffset}
					transform={`rotate(-90 ${size / 2} ${size / 2})`}
				/>
			</svg>
			<div className="wg-ring-label">
				<span className="wg-ring-sec wg-tabular">{clamped}</span>
				<span className="wg-ring-unit">sec</span>
			</div>
		</div>
	);
}
