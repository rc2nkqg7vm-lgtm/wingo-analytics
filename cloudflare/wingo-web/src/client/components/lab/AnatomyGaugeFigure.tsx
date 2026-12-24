import { useState } from "react";

/* Anatomy-inspired interactive isometric SVG calibration instrument.
 * Four-tone shading, heavy base on feet, corner screws, ruler ticks, coil spring,
 * knurled knob, and dial needle driven by the real audited accuracy value.
 */

export function AnatomyGaugeFigure({ accuracyPct }: { accuracyPct: number }) {
	const [overridePct, setOverridePct] = useState<number | null>(null);
	const displayPct = Math.max(0, Math.min(100, overridePct ?? accuracyPct));
	// Map 0..100% onto dial sweep -120° .. +120°
	const needleDeg = -120 + (displayPct / 100) * 240;
	const carriageShift = (displayPct / 100) * 68;

	return (
		<figure className="iso-plate" style={{ margin: 0 }}>
			<div className="iso-plate-bar">
				<span>Fig 1</span>
				<span>Signal Calibration Rig</span>
			</div>
			<div style={{ padding: 12, display: "flex", justifyContent: "center" }}>
				<svg
					viewBox="0 0 440 240"
					style={{ width: "100%", maxWidth: 440, height: "auto", display: "block" }}
					role="img"
					aria-label={`Isometric calibration dial rig reading ${displayPct.toFixed(1)} percent`}
				>
					{/* Base plate feet */}
					<rect x="64" y="188" width="28" height="10" rx="2" fill="#d4d4d4" stroke="#262626" strokeWidth="1" />
					<rect x="348" y="188" width="28" height="10" rx="2" fill="#d4d4d4" stroke="#262626" strokeWidth="1" />

					{/* Heavy extruded isometric base */}
					<polygon points="48,162 220,118 392,162 220,206" fill="#efefef" stroke="#171717" strokeWidth="1.2" />
					<polygon points="48,162 220,206 220,218 48,174" fill="#d4d4d4" stroke="#171717" strokeWidth="1.2" />
					<polygon points="220,206 392,162 392,174 220,218" fill="#bdbdbd" stroke="#171717" strokeWidth="1.2" />

					{/* Corner screws */}
					{[
						[72, 162],
						[220, 126],
						[368, 162],
						[220, 198],
					].map(([cx, cy], idx) => (
						<g key={idx}>
							<circle cx={cx} cy={cy} r="3" fill="#ffffff" stroke="#404040" strokeWidth="0.9" />
							<circle cx={cx} cy={cy} r="1" fill="#171717" />
						</g>
					))}

					{/* Guide rail with ruler ticks */}
					<line x1="120" y1="158" x2="262" y2="122" stroke="#525252" strokeWidth="4" strokeLinecap="round" />
					{[0, 1, 2, 3, 4, 5, 6, 7, 8].map((t) => {
						const frac = t / 8;
						const tx = 128 + frac * 124;
						const ty = 156 - frac * 31;
						return (
							<line
								key={t}
								x1={tx}
								y1={ty + 4}
								x2={tx + 4}
								y2={ty + (t % 4 === 0 ? 11 : 8)}
								stroke={t % 4 === 0 ? "#171717" : "#737373"}
								strokeWidth={t % 4 === 0 ? "1.1" : "0.75"}
							/>
						);
					})}

					{/* Coil spring on rail */}
					<path
						d={`M 134 152 q 4 -8 8 0 t 8 0 t 8 0 t 8 0`}
						transform={`translate(${carriageShift * 0.25} ${-carriageShift * 0.06})`}
						fill="none"
						stroke="#404040"
						strokeWidth="1.2"
					/>

					{/* Sliding probe carriage */}
					<g transform={`translate(${carriageShift} ${-carriageShift * 0.25})`}>
						<polygon points="154,136 184,128 202,136 172,144" fill="#ffffff" stroke="#171717" strokeWidth="1.1" />
						<polygon points="154,136 172,144 172,158 154,150" fill="#e5e5e5" stroke="#171717" strokeWidth="1.1" />
						<polygon points="172,144 202,136 202,150 172,158" fill="#cccccc" stroke="#171717" strokeWidth="1.1" />
						<circle cx="178" cy="134" r="3" fill="#0071e3" />
					</g>

					{/* Upright column & dial gauge housing */}
					<rect x="276" y="76" width="16" height="84" fill="#e5e5e5" stroke="#171717" strokeWidth="1.1" />
					<circle cx="284" cy="70" r="46" fill="#d4d4d4" stroke="#171717" strokeWidth="1.4" />
					<circle cx="284" cy="70" r="39" fill="#ffffff" stroke="#171717" strokeWidth="1.1" />
					{/* Radial gauge ticks */}
					{Array.from({ length: 13 }, (_, idx) => {
						const deg = -120 + idx * 20;
						const rad = ((deg - 90) * Math.PI) / 180;
						const r1 = idx % 3 === 0 ? 28 : 32;
						const r2 = 36;
						return (
							<line
								key={idx}
								x1={284 + Math.cos(rad) * r1}
								y1={70 + Math.sin(rad) * r1}
								x2={284 + Math.cos(rad) * r2}
								y2={70 + Math.sin(rad) * r2}
								stroke={idx === 6 ? "#171717" : "#737373"}
								strokeWidth={idx % 3 === 0 ? "1.3" : "0.8"}
							/>
						);
					})}
					{/* Live dial needle */}
					<g transform={`rotate(${needleDeg.toFixed(1)} 284 70)`} style={{ transition: "transform 360ms cubic-bezier(0.22, 1, 0.36, 1)" }}>
						<line x1="284" y1="78" x2="284" y2="38" stroke="#171717" strokeWidth="2" strokeLinecap="round" />
						<circle cx="284" cy="70" r="4" fill="#0071e3" stroke="#171717" strokeWidth="1" />
					</g>

					{/* Knurled crown knob */}
					<rect x="278" y="18" width="12" height="7" rx="1.5" fill="#e5e5e5" stroke="#171717" strokeWidth="1" />
					<line x1="281" y1="18" x2="281" y2="25" stroke="#737373" strokeWidth="0.7" />
					<line x1="284" y1="18" x2="284" y2="25" stroke="#737373" strokeWidth="0.7" />
					<line x1="287" y1="18" x2="287" y2="25" stroke="#737373" strokeWidth="0.7" />
				</svg>
			</div>
			<div className="iso-plate-foot">
				<label style={{ display: "flex", alignItems: "center", gap: 8 }}>
					Test needle
					<input
						type="range"
						min="0"
						max="100"
						step="0.5"
						value={displayPct}
						onChange={(e) => setOverridePct(Number(e.target.value))}
						style={{ width: 96 }}
					/>
					{overridePct !== null && (
						<button type="button" className="wg-btn" style={{ padding: "2px 8px" }} onClick={() => setOverridePct(null)}>
							Live
						</button>
					)}
				</label>
				<span>{displayPct.toFixed(1)}% {overridePct === null ? "(live)" : "(sim)"}</span>
			</div>
		</figure>
	);
}
