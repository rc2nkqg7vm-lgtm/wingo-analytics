import { useMemo } from "react";

/* Looseleaf-inspired warm paper note specimen using --ll-* tokens
 * and deterministic seeded <svg data-ink> border strokes (no Math.random).
 */

function seeded(seed: number) {
	let s = seed >>> 0;
	return () => {
		s = (s * 1664525 + 1013904223) >>> 0;
		return s / 4294967296;
	};
}

function buildInkRectPath(w: number, h: number, seed: number): string {
	const rand = seeded(seed);
	const j = () => (rand() - 0.5) * 2.4;
	const p = 3;
	const pts: Array<[number, number]> = [
		[p + j(), p + j()],
		[w * 0.33 + j(), p + j()],
		[w * 0.66 + j(), p + j()],
		[w - p + j(), p + j()],
		[w - p + j(), h * 0.5 + j()],
		[w - p + j(), h - p + j()],
		[w * 0.66 + j(), h - p + j()],
		[w * 0.33 + j(), h - p + j()],
		[p + j(), h - p + j()],
		[p + j(), h * 0.5 + j()],
	];
	return (
		"M " +
		pts.map(([x, y]) => `${x.toFixed(1)} ${y.toFixed(1)}`).join(" L ") +
		" Z"
	);
}

export function LooseleafNoteCard({
	title,
	note,
	meta,
	seed = 42,
}: {
	title: string;
	note: string;
	meta: string;
	seed?: number;
}) {
	const d = useMemo(() => buildInkRectPath(360, 148, seed), [seed]);
	return (
		<article className="ll-card" data-slot="looseleaf-card">
			<svg
				data-ink="border"
				className="ll-ink-border"
				viewBox="0 0 360 148"
				preserveAspectRatio="none"
				aria-hidden="true"
			>
				<path
					d={d}
					fill="none"
					stroke="var(--ll-ink)"
					strokeWidth="1.2"
					strokeLinecap="round"
					strokeLinejoin="round"
					opacity="0.72"
				/>
			</svg>
			<div className="ll-meta" style={{ marginBottom: 4 }}>
				Field note · seeded ink border
			</div>
			<h4 className="ll-title">{title}</h4>
			<p style={{ margin: "0 0 8px", fontSize: "0.875rem", lineHeight: 1.55 }}>
				{note}
			</p>
			<div className="ll-meta">{meta}</div>
		</article>
	);
}
