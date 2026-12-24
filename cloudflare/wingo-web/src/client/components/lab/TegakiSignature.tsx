import { useEffect, useState } from "react";
import { TegakiRenderer } from "tegaki";
import caveat from "tegaki/fonts/caveat";

export function TegakiSignature() {
	const [replayKey, setReplayKey] = useState(0);
	const [reduced, setReduced] = useState(false);

	useEffect(() => {
		setReduced(window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false);
	}, []);

	return (
		<div className="wg-card-inset">
			<div
				style={{
					display: "flex",
					justifyContent: "space-between",
					alignItems: "center",
					marginBottom: 8,
				}}
			>
				<span className="wg-kicker">Tegaki · stroke-by-stroke handwriting SVG</span>
				{!reduced && (
					<button
						type="button"
						className="wg-btn"
						onClick={() => setReplayKey((k) => k + 1)}
					>
						Replay ink
					</button>
				)}
			</div>
			<div
				style={{
					minHeight: 72,
					display: "flex",
					alignItems: "center",
					justifyContent: "center",
					color: "var(--wg-text)",
				}}
			>
				{reduced ? (
					<span style={{ fontFamily: "Georgia, serif", fontSize: "2rem", fontWeight: 500 }}>
						Live Observatory
					</span>
				) : (
					<TegakiRenderer
						key={replayKey}
						font={caveat}
						style={{ fontSize: "44px", lineHeight: 1.1 }}
					>
						Live Observatory
					</TegakiRenderer>
				)}
			</div>
		</div>
	);
}
