import { Suspense, lazy, useEffect, useState } from "react";
import { computeSequenceRuns, filterBeadDraws, type PublicDraw } from "../lib/statsEngine.ts";
import type { HomeSubpage } from "./AdminControlDecks.tsx";

const AdminControlDecks = lazy(() => import("./AdminControlDecks.tsx"));

export interface EdgeFreshness {
	snapshot_age_s?: number | null;
	stale?: boolean;
	stale_threshold_s?: number;
	published_at_ms?: number | null;
}

export interface PublicLivePayload {
	generated_at_ist?: string;
	edge_freshness?: EdgeFreshness;
	clock?: {
		period?: string;
		countdown_s?: number;
		phase?: string;
		server_time_ist?: string;
	};
	recent_draws?: PublicDraw[];
	next_1_summary?: {
		target_period?: string;
		expected_draw_time_ist?: string;
		predicted_size?: string;
		predicted_color?: string;
		top3_digits?: number[];
		conviction_tier?: string;
	} | null;
	scorecard?: {
		total_audited?: number;
		size_accuracy_pct?: number;
		color_accuracy_pct?: number;
		top3_accuracy_pct?: number;
		recent_chips?: Array<{ period?: string; predicted_size?: string; hit?: boolean }>;
	};
}

export interface SessionState {
	authenticated: boolean;
	email?: string;
	role?: "owner" | "admin" | "operator" | "viewer";
	isAdmin: boolean;
	isPrivileged?: boolean;
}

const SUBPAGES: Array<{ code: HomeSubpage; label: string }> = [
	{ code: "cockpit", label: "Focal Call & Timer Cockpit" },
	{ code: "bead_road", label: "Casino Bead Road & History" },
	{ code: "calibration", label: "Multi-Horizon & Calibration" },
	{ code: "gpu_radar", label: "Signal Dynamics Radar" },
	{ code: "strategy", label: "Conviction & Watchlist" },
];

function readInitialSubpage(): HomeSubpage {
	try {
		const q = new URLSearchParams(window.location.search).get("view");
		if (q && SUBPAGES.some((s) => s.code === q)) {
			return q as HomeSubpage;
		}
	} catch {
		// ignore url error
	}
	return "cockpit";
}

interface LiveCommandHomeProps {
	live: PublicLivePayload;
	session: SessionState;
	isOfflineCache?: boolean;
	onGoToWatchlist: () => void;
	onGoToResearch: () => void;
}

export function LiveCommandHome({
	live,
	session,
	isOfflineCache = false,
	onGoToWatchlist,
	onGoToResearch,
}: LiveCommandHomeProps) {
	const [subpage, setSubpage] = useState<HomeSubpage>(() => readInitialSubpage());
	const [beadFilter, setBeadFilter] = useState<"all" | "big" | "small" | "violet">("all");
	const [showDetailed, setShowDetailed] = useState(false);

	const privileged = Boolean(session.isPrivileged || session.isAdmin);
	const draws = live.recent_draws || [];
	const filteredDraws = filterBeadDraws(draws, beadFilter);
	const next1 = live.next_1_summary;
	const sc = live.scorecard || {};
	const seq = computeSequenceRuns(draws);

	useEffect(() => {
		try {
			const u = new URL(window.location.href);
			if (u.searchParams.get("view") !== subpage) {
				u.searchParams.set("view", subpage);
				window.history.replaceState(null, "", u.pathname + u.search);
			}
		} catch {
			// ignore history error
		}
	}, [subpage]);

	const freshness = live.edge_freshness;
	const isStaleSnapshot = Boolean(freshness?.stale);
	const recent30 = draws.slice(-30);
	const bigRecent = recent30.filter((d) => String(d.big_small).toLowerCase() === "big").length;
	const smallRecent = recent30.length - bigRecent;
	const bigPct = recent30.length > 0 ? Math.round((bigRecent / recent30.length) * 100) : 50;
	const nextColorLower = String(next1?.predicted_color || "").toLowerCase();
	const focalTone = nextColorLower.includes("violet")
		? "wg-focal-violet"
		: nextColorLower.includes("red")
			? "wg-focal-red"
			: nextColorLower.includes("green")
				? "wg-focal-green"
				: "wg-focal-neutral";

	function onTabKeyDown(e: React.KeyboardEvent<HTMLDivElement>) {
		const idx = SUBPAGES.findIndex((s) => s.code === subpage);
		if (idx < 0) return;
		if (e.key === "ArrowRight") {
			e.preventDefault();
			setSubpage(SUBPAGES[(idx + 1) % SUBPAGES.length].code);
		} else if (e.key === "ArrowLeft") {
			e.preventDefault();
			setSubpage(SUBPAGES[(idx - 1 + SUBPAGES.length) % SUBPAGES.length].code);
		} else if (e.key === "Home") {
			e.preventDefault();
			setSubpage(SUBPAGES[0].code);
		} else if (e.key === "End") {
			e.preventDefault();
			setSubpage(SUBPAGES[SUBPAGES.length - 1].code);
		}
	}

	return (
		<div>
			{(isOfflineCache || isStaleSnapshot) && (
				<div className="wg-degraded-banner" role="status" aria-live="polite" style={{ marginTop: 16 }}>
					<span className={`wg-status-pill ${isOfflineCache ? "wg-status-degraded" : "wg-status-stale"}`}>
						{isOfflineCache ? "Offline Cache" : "Stale Snapshot"}
					</span>
					<span>
						{isOfflineCache
							? "Showing last locally cached snapshot while reconnecting to Cloudflare Edge."
							: `Edge snapshot age is ${typeof freshness?.snapshot_age_s === "number" ? `${freshness.snapshot_age_s}s` : "unknown"} (threshold ${freshness?.stale_threshold_s ?? 45}s).`}
					</span>
				</div>
			)}
			<section className="wg-card" style={{ marginTop: 18 }}>
				<div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
					<div>
						<div className="wg-kicker">Modular Linked Workspaces · Live AI Command Home</div>
						<p className="wg-sub" style={{ marginTop: 4 }}>
							{privileged
								? `Full ${(session.role || "owner").toUpperCase()} Workspace Active (GPU & Telegram Decks Unlocked)`
								: "Read-Only Consumer Signal View (Proprietary Controls & Origin Internals Locked)"}
						</p>
					</div>
					<button type="button" className="wg-btn" onClick={onGoToResearch}>
						Open Statistical Research
					</button>
				</div>
				<div
					className="wg-subnav"
					role="tablist"
					aria-label="Live AI Command Workspaces"
					onKeyDown={onTabKeyDown}
				>
					{SUBPAGES.map((s) => (
						<button
							key={s.code}
							id={`wg-tab-${s.code}`}
							type="button"
							role="tab"
							aria-selected={subpage === s.code}
							aria-controls={`wg-panel-${s.code}`}
							tabIndex={subpage === s.code ? 0 : -1}
							className={`wg-btn ${subpage === s.code ? "wg-btn-primary" : ""}`}
							onClick={() => setSubpage(s.code)}
						>
							{s.label}
						</button>
					))}
				</div>
			</section>

			<div
				id={`wg-panel-${subpage}`}
				role="tabpanel"
				aria-labelledby={`wg-tab-${subpage}`}
			>
			{subpage === "cockpit" && (
				<>
					<section className="wg-grid">
						<div className={`wg-card wg-focal-card ${focalTone}`}>
							<div className="wg-kicker">Next-1 Summary Call</div>
							<div className="wg-metric">
								{next1 ? `${next1.predicted_size} · ${next1.predicted_color}` : "Awaiting Draw"}
							</div>
							<p className="wg-sub wg-tabular">
								Target: {next1?.target_period || "-"} · Tier: {next1?.conviction_tier || "MODERATE"}
							</p>
							{next1?.top3_digits && next1.top3_digits.length > 0 && (
								<div className="wg-digit-pills" aria-label="Top predicted digits">
									{next1.top3_digits.map((d) => (
										<span key={d} className="wg-digit-pill wg-tabular">
											#{d}
										</span>
									))}
								</div>
							)}
						</div>
						<div className="wg-card">
							<div className="wg-kicker">Audited Size Hit Rate</div>
							<div className="wg-metric">{(sc.size_accuracy_pct ?? 50.0).toFixed(1)}%</div>
							<p className="wg-sub wg-tabular">{sc.total_audited ?? 0} Audited Settled Draws</p>
							<div className="wg-balance-wrap" aria-label={`Recent Big ${bigPct}% vs Small ${100 - bigPct}%`}>
								<div className="wg-balance-labels wg-tabular">
									<span>Big {bigRecent} ({bigPct}%)</span>
									<span>Small {smallRecent} ({100 - bigPct}%)</span>
								</div>
								<div className="wg-balance-track">
									<div className="wg-balance-big" style={{ width: `${bigPct}%` }} />
								</div>
							</div>
						</div>
						<div className="wg-card">
							<div className="wg-kicker">Color / Top-3 Hit Rate</div>
							<div className="wg-metric">
								{(sc.color_accuracy_pct ?? 40.0).toFixed(1)}% / {(sc.top3_accuracy_pct ?? 30.0).toFixed(1)}%
							</div>
							<p className="wg-sub">Verified Empirical Ledger</p>
						</div>
					</section>
					<section className="wg-card" style={{ marginTop: 18 }}>
						<div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
							<div className="wg-kicker">Quick Jump to Linked Workspaces</div>
							<button
								type="button"
								className="wg-btn"
								aria-expanded={showDetailed}
								onClick={() => setShowDetailed((v) => !v)}
							>
								{showDetailed ? "Hide Detailed Raw Feed" : "Show All Detailed Information"}
							</button>
						</div>
						<div className="wg-btn-row" style={{ marginTop: 10 }}>
							<button type="button" className="wg-btn" onClick={() => setSubpage("bead_road")}>Casino Bead Road</button>
							<button type="button" className="wg-btn" onClick={() => setSubpage("calibration")}>Calibration</button>
							<button type="button" className="wg-btn" onClick={() => setSubpage("gpu_radar")}>Signal Radar</button>
							<button type="button" className="wg-btn" onClick={() => setSubpage("strategy")}>Strategy &amp; Watchlist</button>
						</div>
						{showDetailed && (
							<div style={{ marginTop: 12 }}>
								<p className="wg-sub">
									Snapshot IST: {live.generated_at_ist || "-"} · Expected Next Draw:{" "}
									{next1?.expected_draw_time_ist || "-"} · Clock: {live.clock?.server_time_ist || "-"}
								</p>
								<details className="wg-details" open>
									<summary>Raw Edge Snapshot JSON</summary>
									<pre className="wg-pre">{JSON.stringify(live, null, 2)}</pre>
								</details>
							</div>
						)}
					</section>
				</>
			)}

			{subpage === "bead_road" && (
				<>
					<section className="wg-card" style={{ marginTop: 18 }}>
						<div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
							<div className="wg-kicker">YaarWin Casino Bead Road ({filteredDraws.length} shown)</div>
							<div className="wg-btn-row">
								{(
									[
										["all", "All Draws"],
										["big", "Big [B]"],
										["small", "Small [S]"],
										["violet", "Violets (0/5)"],
									] as const
								).map(([code, lbl]) => (
									<button
										key={code}
										type="button"
										className={`wg-btn ${beadFilter === code ? "wg-btn-primary" : ""}`}
										onClick={() => setBeadFilter(code)}
									>
										{lbl}
									</button>
								))}
							</div>
						</div>
						<div className="wg-beads">
							{filteredDraws.slice(-30).map((d) => {
								const cls =
									d.number === 0 || d.number === 5 || d.color.toLowerCase().includes("violet")
										? "wg-violet"
										: d.color.toLowerCase().includes("red")
											? "wg-red"
											: "wg-green";
								return (
									<div
										key={d.period}
										className={`wg-bead ${cls}`}
										title={`${d.period} · ${d.big_small}`}
										aria-label={`Draw ${d.period}: number ${d.number}, ${d.big_small}, ${d.color}`}
									>
										{d.number}
									</div>
								);
							})}
						</div>
					</section>
					<section className="wg-card" style={{ marginTop: 18 }}>
						<div className="wg-kicker">Recent Settlement Chips &amp; Full Table</div>
						<div className="wg-chips">
							{(sc.recent_chips || []).map((c, idx) => (
								<span key={`${c.period || idx}`} className={c.hit ? "wg-chip-hit" : "wg-chip-miss"}>
									{c.hit ? "HIT" : "MISS"} · {c.period} ({c.predicted_size})
								</span>
							))}
						</div>
						<details className="wg-details" style={{ marginTop: 12 }}>
							<summary>Show All Detailed Settled Draws Table ({draws.length} rounds)</summary>
							<div style={{ overflowX: "auto", marginTop: 8 }}>
								<table className="wg-table">
									<thead>
										<tr>
											<th>Period</th>
											<th>Digit</th>
											<th>Size</th>
											<th>Color</th>
										</tr>
									</thead>
									<tbody>
										{draws.slice().reverse().map((d) => (
											<tr key={`br-${d.period}`}>
												<td>{d.period}</td>
												<td>{d.number}</td>
												<td>{d.big_small}</td>
												<td>{d.color}</td>
											</tr>
										))}
									</tbody>
								</table>
							</div>
						</details>
					</section>
				</>
			)}

			{subpage === "calibration" && (
				<section className="wg-card" style={{ marginTop: 18 }}>
					<div className="wg-kicker">Empirical Accuracy &amp; Calibration Barometer</div>
					<div className="wg-grid">
						<div className="wg-card">
							<div className="wg-kicker">Size Accuracy</div>
							<div className="wg-metric">{(sc.size_accuracy_pct ?? 50.0).toFixed(1)}%</div>
						</div>
						<div className="wg-card">
							<div className="wg-kicker">Color Accuracy</div>
							<div className="wg-metric">{(sc.color_accuracy_pct ?? 40.0).toFixed(1)}%</div>
						</div>
						<div className="wg-card">
							<div className="wg-kicker">Top-3 Digit Accuracy</div>
							<div className="wg-metric">{(sc.top3_accuracy_pct ?? 30.0).toFixed(1)}%</div>
						</div>
					</div>
					<details className="wg-details" style={{ marginTop: 12 }}>
						<summary>Show All Audited Scorecard Details</summary>
						<pre className="wg-pre">{JSON.stringify(sc, null, 2)}</pre>
					</details>
				</section>
			)}

			{subpage === "gpu_radar" && (
				<section className="wg-card" style={{ marginTop: 18 }}>
					<div className="wg-kicker">Live Sequence Dynamics &amp; Streak Pressure</div>
					<div className="wg-grid">
						<div className="wg-card">
							<div className="wg-kicker">Active Streak</div>
							<div className="wg-metric">{seq.currentStreak.label} × {seq.currentStreak.length}</div>
						</div>
						<div className="wg-card">
							<div className="wg-kicker">Longest Big / Small Run</div>
							<div className="wg-metric">{seq.longestBigRun} / {seq.longestSmallRun}</div>
						</div>
						<div className="wg-card">
							<div className="wg-kicker">Transition Counts (B→B / B→S / S→B / S→S)</div>
							<div className="wg-metric" style={{ fontSize: 18 }}>
								{seq.transitionMatrix.bigToBig} / {seq.transitionMatrix.bigToSmall} /{" "}
								{seq.transitionMatrix.smallToBig} / {seq.transitionMatrix.smallToSmall}
							</div>
						</div>
					</div>
				</section>
			)}

			{subpage === "strategy" && (
				<section className="wg-card" style={{ marginTop: 18 }}>
					<div className="wg-kicker">Signal Conviction Tiers &amp; Watchlist Access</div>
					<p className="wg-sub" style={{ marginTop: 6 }}>
						Current Next-1 Conviction: <strong>{next1?.conviction_tier || "MODERATE"}</strong> · Target{" "}
						<strong>{next1?.target_period || "-"}</strong>. Save target notes privately in your signed-in Watchlist.
					</p>
					<div style={{ marginTop: 12 }}>
						<button type="button" className="wg-btn wg-btn-primary" onClick={onGoToWatchlist}>
							Open Watchlist &amp; Sign In
						</button>
					</div>
				</section>
			)}
			</div>

			{privileged && (
				<Suspense fallback={<div className="wg-card" style={{ marginTop: 16 }}>Loading privileged operator controls...</div>}>
					<AdminControlDecks section={subpage} roleLabel={session.role || "owner"} />
				</Suspense>
			)}
		</div>
	);
}
