import { useEffect, useMemo, useRef, useState } from "react";
import { buildPigmentRampComparison } from "../../lib/spectralRamp.ts";

export function TextureStudiesPanel() {
	const [pigmentA, setPigmentA] = useState("#002185");
	const [pigmentB, setPigmentB] = useState("#fcd200");
	const [doodleReady, setDoodleReady] = useState(false);
	const doodleHostRef = useRef<HTMLDivElement | null>(null);

	useEffect(() => {
		let cancelled = false;
		void import("css-doodle").then(() => {
			if (!cancelled) setDoodleReady(true);
		});
		return () => {
			cancelled = true;
		};
	}, []);

	// Inject declarative <css-doodle> rules once the custom element is defined
	useEffect(() => {
		if (!doodleReady || !doodleHostRef.current) return;
		const host = doodleHostRef.current;
		host.innerHTML = "";
		const el = document.createElement("css-doodle");
		el.setAttribute("aria-hidden", "true");
		el.textContent = `
			@grid: 8 / 100% 200px;
			background: @pick(#0f172a, #1e293b, #334155, #0071e3);
			border-radius: @pick(100% 0 0 0, 0 100% 0 0, 0 0 100% 0, 0 0 0 100%);
			opacity: @rand(0.45, 0.95);
			transform: scale(@rand(0.85, 1));
		`;
		host.appendChild(el);
	}, [doodleReady]);

	const ramp = useMemo(
		() => buildPigmentRampComparison(pigmentA, pigmentB, 9),
		[pigmentA, pigmentB],
	);

	return (
		<div className="wg-grid-2">
			<div className="wg-card-inset">
				<div className="wg-kicker" style={{ marginBottom: 8 }}>
					spectral.js · Kubelka-Munk pigment mixing vs linear RGB
				</div>
				<div style={{ display: "flex", gap: 12, alignItems: "center", marginBottom: 12 }}>
					<label className="wg-sub" style={{ display: "flex", alignItems: "center", gap: 6 }}>
						Pigment A
						<input
							type="color"
							value={pigmentA}
							onChange={(e) => setPigmentA(e.target.value)}
							aria-label="Pigment A color"
						/>
					</label>
					<label className="wg-sub" style={{ display: "flex", alignItems: "center", gap: 6 }}>
						Pigment B
						<input
							type="color"
							value={pigmentB}
							onChange={(e) => setPigmentB(e.target.value)}
							aria-label="Pigment B color"
						/>
					</label>
				</div>
				<div className="wg-sub" style={{ marginBottom: 4 }}>
					Spectral (Kubelka-Munk reflectance — vivid green from blue + yellow)
				</div>
				<div className="wg-ramp-strip" role="img" aria-label="Spectral Kubelka-Munk gradient">
					{ramp.spectralHex.map((hex, idx) => (
						<div key={`sp-${idx}`} style={{ background: hex }} title={hex} />
					))}
				</div>
				<div className="wg-sub" style={{ margin: "12px 0 4px" }}>
					Naive linear RGB (turns muddy mid-ramp)
				</div>
				<div className="wg-ramp-strip" role="img" aria-label="Naive linear RGB gradient">
					{ramp.rgbHex.map((hex, idx) => (
						<div key={`rgb-${idx}`} style={{ background: hex }} title={hex} />
					))}
				</div>
			</div>

			<div className="wg-card-inset">
				<div className="wg-kicker" style={{ marginBottom: 8 }}>
					css-doodle · bounded @grid: 8 generative tile art
				</div>
				<div
					ref={doodleHostRef}
					aria-hidden="true"
					style={{
						borderRadius: 8,
						overflow: "hidden",
						minHeight: 200,
						background: "#0f172a",
						border: "1px solid var(--wg-border)",
					}}
				/>
				<p className="wg-sub" style={{ marginTop: 8 }}>
					Decorative CSS grid custom element (aria-hidden, 64 cells capped).
				</p>
			</div>
		</div>
	);
}
