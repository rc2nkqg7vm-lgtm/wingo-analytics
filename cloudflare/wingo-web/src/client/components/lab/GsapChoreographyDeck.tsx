import { useEffect, useRef, useState } from "react";
import { gsap } from "gsap";

export function GsapChoreographyDeck() {
	const rootRef = useRef<HTMLDivElement | null>(null);
	const [runKey, setRunKey] = useState(0);

	useEffect(() => {
		const el = rootRef.current;
		if (!el) return;
		const mm = gsap.matchMedia();
		mm.add("(prefers-reduced-motion: no-preference)", () => {
			const nodes = el.querySelectorAll(".wg-gsap-bar");
			gsap.fromTo(
				nodes,
				{ opacity: 0.25, y: 12, scaleX: 0.2, transformOrigin: "left center" },
				{
					opacity: 1,
					y: 0,
					scaleX: 1,
					duration: 0.55,
					stagger: 0.08,
					ease: "power3.out",
				},
			);
		});
		return () => {
			mm.revert();
		};
	}, [runKey]);

	const stages = [
		{ label: "HMAC ingest", pct: 92 },
		{ label: "Edge KV sync", pct: 78 },
		{ label: "SSR bootstrap", pct: 96 },
		{ label: "Client hydrate", pct: 84 },
	];

	return (
		<div ref={rootRef} className="wg-card-inset">
			<div
				style={{
					display: "flex",
					justifyContent: "space-between",
					alignItems: "center",
					marginBottom: 12,
					gap: 8,
				}}
			>
				<span className="wg-kicker">GSAP timeline · matchMedia safe</span>
				<button
					type="button"
					className="wg-btn"
					onClick={() => setRunKey((k) => k + 1)}
				>
					Replay sequence
				</button>
			</div>
			<div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
				{stages.map((st) => (
					<div key={st.label} className="wg-bar-row" style={{ gridTemplateColumns: "110px 1fr 44px" }}>
						<span className="wg-sub">{st.label}</span>
						<div className="wg-progress-track">
							<div
								className="wg-gsap-bar wg-progress-fill"
								style={{ width: `${st.pct}%` }}
							/>
						</div>
						<span className="wg-mono" style={{ fontSize: "0.75rem", textAlign: "right" }}>
							{st.pct}%
						</span>
					</div>
				))}
			</div>
		</div>
	);
}
