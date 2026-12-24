import { useEffect, useRef, useState } from "react";

/* Pixelcore-inspired procedural deferred-lit pixel scene (no sprite sheets,
 * integer 240x135 buffer displayed pixelated, seeded PRNG, Final/Albedo/Normal/Light views).
 */

type ViewMode = "final" | "albedo" | "normal" | "light";

const W = 240;
const H = 135;

function mulberry32(seed: number) {
	let a = seed >>> 0;
	return () => {
		a |= 0;
		a = (a + 0x6d2b79f5) | 0;
		let t = Math.imul(a ^ (a >>> 15), 1 | a);
		t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
		return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
	};
}

export function PixelCoreScene() {
	const canvasRef = useRef<HTMLCanvasElement | null>(null);
	const [view, setView] = useState<ViewMode>("final");

	useEffect(() => {
		const canvas = canvasRef.current;
		if (!canvas) return;
		const ctx = canvas.getContext("2d");
		if (!ctx) return;

		const img = ctx.createImageData(W, H);
		const data = img.data;
		const rng = mulberry32(20261224);

		// Build deterministic ridge profiles for 3 planes
		const farRidge = new Int16Array(W);
		const midRidge = new Int16Array(W);
		for (let x = 0; x < W; x += 1) {
			farRidge[x] = Math.round(52 + Math.sin(x * 0.04) * 14 + Math.cos(x * 0.09) * 6);
			midRidge[x] = Math.round(78 + Math.sin(x * 0.07 + 1.1) * 10 + Math.cos(x * 0.14) * 4);
		}
		// Pre-placed beacon tower + lamp coordinates
		const towerX = 164;
		const lampX = towerX + 6;
		const lampY = 58;
		const stars: Array<[number, number]> = [];
		for (let i = 0; i < 24; i += 1) {
			stars.push([Math.floor(rng() * W), Math.floor(rng() * 44)]);
		}
		const starSet = new Set(stars.map(([x, y]) => `${x},${y}`));

		const quant = (v: number) => Math.max(0, Math.min(255, Math.round(v / 32) * 32));

		for (let y = 0; y < H; y += 1) {
			for (let x = 0; x < W; x += 1) {
				let ar = 28, ag = 36, ab = 56; // sky albedo
				let nx = 0, ny = 0, nz = 1;
				let emissive = 0;

				if (y >= midRidge[x]) {
					// Near plane terrain
					ar = 52; ag = 62; ab = 78;
					const slope = x > 0 ? midRidge[x] - midRidge[x - 1] : 0;
					nx = -slope * 0.35; ny = -0.35; nz = 0.85;
				} else if (y >= farRidge[x]) {
					// Far plane ridge
					ar = 38; ag = 48; ab = 72;
					const slope = x > 0 ? farRidge[x] - farRidge[x - 1] : 0;
					nx = -slope * 0.2; ny = -0.25; nz = 0.92;
				} else if (starSet.has(`${x},${y}`)) {
					ar = 220; ag = 228; ab = 244; emissive = 1.0;
				}

				// Procedural observatory tower (shape + form + material)
				if (x >= towerX && x <= towerX + 12 && y >= 56 && y <= 98) {
					ar = 128; ag = 136; ab = 148;
					nx = x < towerX + 6 ? -0.65 : 0.65;
					ny = 0; nz = 0.75;
					if (x >= lampX - 2 && x <= lampX + 2 && y >= lampY - 2 && y <= lampY + 2) {
						ar = 250; ag = 204; ab = 98;
						emissive = 1.0;
					}
				}

				const nLen = Math.hypot(nx, ny, nz) || 1;
				nx /= nLen; ny /= nLen; nz /= nLen;

				// Key light + local tower lamp
				const dx = lampX - x;
				const dy = lampY - y;
				const d = Math.hypot(dx, dy) + 1;
				const keyDot = Math.max(0.25, nx * -0.55 + ny * -0.6 + nz * 0.58);
				const lampFalloff = Math.max(0, 1 - d / 68);
				const lampTerm = lampFalloff * lampFalloff * 1.45;
				const lum = Math.min(1.4, emissive > 0 ? 1.2 : keyDot * 0.78 + lampTerm + 0.14);

				let r = ar, g = ag, b = ab;
				if (view === "normal") {
					r = Math.round((nx * 0.5 + 0.5) * 255);
					g = Math.round((ny * 0.5 + 0.5) * 255);
					b = Math.round((nz * 0.5 + 0.5) * 255);
				} else if (view === "light") {
					const lv = quant(lum * 195);
					r = lv; g = lv; b = lv;
				} else if (view === "final") {
					r = quant(ar * lum + lampTerm * 90);
					g = quant(ag * lum + lampTerm * 64);
					b = quant(ab * lum + lampTerm * 22);
				}

				const i = (y * W + x) * 4;
				data[i] = r;
				data[i + 1] = g;
				data[i + 2] = b;
				data[i + 3] = 255;
			}
		}
		ctx.putImageData(img, 0, 0);
	}, [view]);

	return (
		<div className="wg-card-inset">
			<div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8, marginBottom: 8 }}>
				<span className="wg-kicker">PixelCore · 240×135 deferred-lit procedural scene</span>
				<div className="wg-btn-row">
					{(["final", "albedo", "normal", "light"] as const).map((v) => (
						<button
							key={v}
							type="button"
							className={`wg-btn ${view === v ? "wg-btn-primary" : ""}`}
							onClick={() => setView(v)}
						>
							{v}
						</button>
					))}
				</div>
			</div>
			<canvas
				ref={canvasRef}
				width={W}
				height={H}
				className="wg-lab-pixel"
				aria-label={`PixelCore procedural scene rendered in ${view} buffer view`}
			/>
			<p className="wg-sub" style={{ marginTop: 8 }}>
				No sprite sheets. Computed 2D normals + palette snap + seeded PRNG.
			</p>
		</div>
	);
}
