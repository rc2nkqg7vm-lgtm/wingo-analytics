import spectral from "spectral.js";

export interface RampComparison {
	spectralHex: string[];
	rgbHex: string[];
}

function parseHex(hex: string): [number, number, number] {
	const clean = hex.replace("#", "").trim();
	const full =
		clean.length === 3
			? clean
					.split("")
					.map((c) => c + c)
					.join("")
			: clean;
	const n = Number.parseInt(full, 16);
	return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

function toHex(r: number, g: number, b: number): string {
	const clamp = (v: number) => Math.max(0, Math.min(255, Math.round(v)));
	return (
		"#" +
		[clamp(r), clamp(g), clamp(b)]
			.map((v) => v.toString(16).padStart(2, "0"))
			.join("")
	);
}

/** Computes side-by-side Kubelka-Munk pigment mixing (spectral.js) vs naive linear RGB blending. */
export function buildPigmentRampComparison(
	startHex: string,
	endHex: string,
	steps = 9,
): RampComparison {
	const c1 = new spectral.Color(startHex);
	const c2 = new spectral.Color(endHex);
	const spectralHex = spectral.palette(c1, c2, steps).map((c) => c.toString());

	const [r1, g1, b1] = parseHex(startHex);
	const [r2, g2, b2] = parseHex(endHex);
	const rgbHex: string[] = [];
	for (let i = 0; i < steps; i += 1) {
		const t = steps > 1 ? i / (steps - 1) : 0;
		rgbHex.push(toHex(r1 + (r2 - r1) * t, g1 + (g2 - g1) * t, b1 + (b2 - b1) * t));
	}
	return { spectralHex, rgbHex };
}
