import { Suspense, lazy, useState } from "react";
import type { PublicLivePayload } from "../LiveCommandHome.tsx";
import { Alert, Badge, Card, CardContent, CardDescription, CardHeader, CardTitle, Separator } from "../ui/Primitives.tsx";
import { AnatomyGaugeFigure } from "./AnatomyGaugeFigure.tsx";
import { AsciiTelemetryPanel } from "./AsciiTelemetryPanel.tsx";
import { CanvasFluidStage } from "./CanvasFluidStage.tsx";
import { CloudLabCanvas } from "./CloudLabCanvas.tsx";
import { GlslStudyCanvas } from "./GlslStudyCanvas.tsx";
import { GsapChoreographyDeck } from "./GsapChoreographyDeck.tsx";
import { LooseleafNoteCard } from "./LooseleafNoteCard.tsx";
import { MapPosterWorkflow } from "./MapPosterWorkflow.tsx";
import { PixelCoreScene } from "./PixelCoreScene.tsx";
import { TegakiSignature } from "./TegakiSignature.tsx";
import { TextureStudiesPanel } from "./TextureStudiesPanel.tsx";

const ThreeSignalWorld = lazy(() =>
	import("./ThreeSignalWorld.tsx").then((m) => ({ default: m.ThreeSignalWorld })),
);

type LabTab = "worlds" | "motion" | "texture" | "specs";

const LAB_TABS: Array<{ code: LabTab; label: string }> = [
	{ code: "worlds", label: "Worlds & Instruments" },
	{ code: "motion", label: "Motion & ASCII" },
	{ code: "texture", label: "Texture, Shaders & UI" },
	{ code: "specs", label: "Spec Sheets & Matrix" },
];

export default function ObservatoryLab({ live }: { live: PublicLivePayload }) {
	const [labTab, setLabTab] = useState<LabTab>("worlds");
	const draws = live.recent_draws || [];
	const accuracyPct = live.scorecard?.size_accuracy_pct ?? 50.0;
	const period = live.clock?.period || "-";
	const countdownS = live.clock?.countdown_s ?? 0;

	return (
		<div style={{ marginTop: 20 }}>
			<Card>
				<CardHeader>
					<div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
						<Badge>Experience mode · lazy chunk</Badge>
						<span className="wg-kicker">Zero impact on Live AI Command Home initial bundle</span>
					</div>
					<CardTitle>Observatory Lab</CardTitle>
					<CardDescription>
						Interactive showcase isolating 3D worlds, procedural shaders, motion choreography, pigment mixing, and monochrome drafting specifications away from the 30-second operating cockpit.
					</CardDescription>
				</CardHeader>
				<CardContent>
					<div className="wg-subnav" role="tablist" aria-label="Observatory Lab sections">
						{LAB_TABS.map((t) => (
							<button
								key={t.code}
								type="button"
								role="tab"
								aria-selected={labTab === t.code}
								className={`wg-btn ${labTab === t.code ? "wg-btn-primary" : ""}`}
								onClick={() => setLabTab(t.code)}
							>
								{t.label}
							</button>
						))}
					</div>
				</CardContent>
			</Card>

			{labTab === "worlds" && (
				<div className="wg-grid-2" style={{ marginTop: 16 }}>
					<AnatomyGaugeFigure accuracyPct={accuracyPct} />
					<Suspense fallback={<div className="wg-card-inset wg-lab-canvas">Loading 3D scene...</div>}>
						<ThreeSignalWorld draws={draws} />
					</Suspense>
					<CloudLabCanvas />
					<PixelCoreScene />
				</div>
			)}

			{labTab === "motion" && (
				<div style={{ display: "flex", flexDirection: "column", gap: 16, marginTop: 16 }}>
					<GsapChoreographyDeck />
					<TegakiSignature />
					<AsciiTelemetryPanel />
				</div>
			)}

			{labTab === "texture" && (
				<div style={{ display: "flex", flexDirection: "column", gap: 16, marginTop: 16 }}>
					<CanvasFluidStage period={period} countdownS={countdownS} />
					<TextureStudiesPanel />
					<div className="wg-grid-2" style={{ marginTop: 0 }}>
						<GlslStudyCanvas />
						<div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
							<LooseleafNoteCard
								title="Field note on edge freshness"
								note="Snapshots older than 45 seconds surface an explicit stale indicator so observers never confuse cached state with live telemetry."
								meta="Adapted from looseleaf --ll-* tokens · deterministic ink SVG"
								seed={108}
							/>
							<MapPosterWorkflow />
						</div>
					</div>
				</div>
			)}

			{labTab === "specs" && (
				<div style={{ display: "flex", flexDirection: "column", gap: 16, marginTop: 16 }}>
					<Card>
						<CardHeader>
							<CardTitle>Standalone monochrome reference sheets</CardTitle>
							<CardDescription>
								Self-contained HTML artifacts served under strict CSP v3 nonces.
							</CardDescription>
						</CardHeader>
						<CardContent>
							<div className="wg-spec-links">
								<a className="wg-spec-link" href="/specs/card-architecture.html" target="_blank" rel="noopener noreferrer">
									<span className="wg-kicker">dimensional-drawing</span>
									<strong style={{ fontWeight: 500 }}>UI-CARD-001 spec sheet</strong>
									<span className="wg-sub">Variable codes, formulas, hatched shadow envelope &amp; exploded stack</span>
								</a>
								<a className="wg-spec-link" href="/specs/card-motion.html" target="_blank" rel="noopener noreferrer">
									<span className="wg-kicker">dimensional-drawing-motion</span>
									<strong style={{ fontWeight: 500 }}>11s line-draw motion film</strong>
									<span className="wg-sub">Pure render(t) camera pan, strokes-first layer lift &amp; scrubber</span>
								</a>
								<a className="wg-spec-link" href="/specs/hairline-signal.html" target="_blank" rel="noopener noreferrer">
									<span className="wg-kicker">hairline-create · hairline-adopt</span>
									<strong style={{ fontWeight: 500 }}>Isometric signal-ring figure</strong>
									<span className="wg-sub">Rounded solids rebuilt from the 30s mark answering the pointer</span>
								</a>
							</div>
							<Separator />
							<Alert tone="neutral">
								<strong>Honest Tailwind v4 note (shadcn, liquid-glass, looseleaf):</strong>{" "}
								<code>cloudflare/wingo-web</code> uses vanilla CSS tokens rather than Tailwind v4. Per{" "}
								<code>liquid-glass</code> Hard Rule #1/#4, its WebGL2 shaders are not re-implemented or faked; install via{" "}
								<code>npx shadcn@4.24.1 add ...</code> after an optional Tailwind v4 migration while keeping{" "}
								<code>npm audit --audit-level=high</code> at 0 vulnerabilities. Full 21-skill status lives in{" "}
								<code>cloudflare/wingo-web/DESIGN.md</code>.
							</Alert>
						</CardContent>
					</Card>
				</div>
			)}
		</div>
	);
}
