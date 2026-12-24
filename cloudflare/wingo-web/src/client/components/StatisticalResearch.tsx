import { useEffect, useState } from "react";
import {
	computeDigitOmissions,
	computeResearchAudit,
	computeSequenceRuns,
} from "../lib/statsEngine.ts";
import type { PublicLivePayload, SessionState } from "./LiveCommandHome.tsx";

type ResearchSubtab = "overview" | "distributions" | "omission" | "sequences" | "detailed";

interface OriginStatisticalAudit {
	status?: string;
	count?: number;
	window?: string;
	chi_square_digits?: Record<string, unknown>;
	binomial_big_small?: Record<string, unknown>;
	runs_big_small?: Record<string, unknown>;
	shannon_entropy?: Record<string, unknown>;
}

function escapeCsvCell(val: unknown): string {
	const raw = String(val ?? "");
	const neutralized = /^[=+\-@\t\r]/.test(raw) ? `'${raw}` : raw;
	return `"${neutralized.replace(/"/g, '""')}"`;
}

export function StatisticalResearch({
	live,
	session,
}: {
	live: PublicLivePayload;
	session: SessionState;
}) {
	const [subtab, setSubtab] = useState<ResearchSubtab>("overview");
	const [windowChoice, setWindowChoice] = useState<string>("all");
	const [originStats, setOriginStats] = useState<OriginStatisticalAudit | null>(null);
	const [originErr, setOriginErr] = useState<string>("");

	const privileged = Boolean(session.isPrivileged || session.isAdmin);
	const draws = live.recent_draws || [];
	const audit = computeResearchAudit(draws);
	const omissions = computeDigitOmissions(draws);
	const seq = computeSequenceRuns(draws);

	useEffect(() => {
		if (!privileged) {
			setOriginStats(null);
			return;
		}
		let cancelled = false;
		async function fetchArchiveAudit() {
			setOriginErr("");
			try {
				const res = await fetch(
					`/api/admin/research?window=${encodeURIComponent(windowChoice)}`,
					{ credentials: "same-origin" },
				);
				if (!res.ok) {
					if (!cancelled) setOriginErr(`Archive audit unavailable (HTTP ${res.status})`);
					return;
				}
				const data = (await res.json()) as OriginStatisticalAudit;
				if (!cancelled) setOriginStats(data);
			} catch {
				if (!cancelled) setOriginErr("Could not reach origin research endpoint.");
			}
		}
		void fetchArchiveAudit();
		return () => {
			cancelled = true;
		};
	}, [privileged, windowChoice]);

	function downloadCsv() {
		const header = ["period", "number", "big_small", "color"].join(",");
		const rows = draws.map((d) =>
			[d.period, d.number, d.big_small, d.color].map(escapeCsvCell).join(","),
		);
		const blob = new Blob([[header, ...rows].join("\n")], { type: "text/csv;charset=utf-8" });
		const url = URL.createObjectURL(blob);
		const a = document.createElement("a");
		a.href = url;
		a.download = `wingo_edge_research_${Date.now()}.csv`;
		a.click();
		URL.revokeObjectURL(url);
	}

	return (
		<div style={{ marginTop: 18 }}>
			<section className="wg-card">
				<div className="wg-kicker">Empirical Rigor &amp; Randomness Audit</div>
				<h2 style={{ margin: "6px 0" }}>Statistical &amp; Quantitative Research Observatory</h2>
				<p className="wg-sub">
					Live window: <strong>{audit.total}</strong> settled draws from Edge KV
					{privileged && originStats?.count
						? ` · Full DuckDB Origin Archive: ${originStats.count.toLocaleString()} draws (${windowChoice})`
						: ""}
				</p>
				<div className="wg-subnav" role="tablist" aria-label="Statistical Research Subtabs">
					{(
						[
							["overview", "Overview & Tests"],
							["distributions", "Distributions"],
							["omission", "Omission & Gaps"],
							["sequences", "Sequences & Runs"],
							["detailed", "All Detailed Data & Export"],
						] as const
					).map(([code, lbl]) => (
						<button
							key={code}
							type="button"
							role="tab"
							aria-selected={subtab === code}
							className={`wg-btn ${subtab === code ? "wg-btn-primary" : ""}`}
							onClick={() => setSubtab(code)}
						>
							{lbl}
						</button>
					))}
				</div>
			</section>

			{privileged && (
				<section className="wg-card" style={{ marginTop: 14 }}>
					<div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
						<div className="wg-kicker">Full DuckDB Archive Statistical Audit ({session.role || "owner"})</div>
						<div className="wg-btn-row">
							{["all", "1h", "6h", "12h", "24h", "7d", "30d"].map((w) => (
								<button
									key={w}
									type="button"
									className={`wg-btn ${windowChoice === w ? "wg-btn-primary" : ""}`}
									onClick={() => setWindowChoice(w)}
								>
									{w}
								</button>
							))}
						</div>
					</div>
					{originErr && <p className="wg-sub" style={{ marginTop: 8 }}>{originErr}</p>}
					{originStats && (
						<details className="wg-details" open>
							<summary>
								Full Archive Summary ({originStats.count?.toLocaleString() ?? 0} draws · status={originStats.status})
							</summary>
							<pre className="wg-pre">{JSON.stringify(originStats, null, 2)}</pre>
						</details>
					)}
				</section>
			)}

			{subtab === "overview" && (
				<section className="wg-grid">
					<div className="wg-card">
						<div className="wg-kicker">Big / Small Split</div>
						<div className="wg-metric">{audit.bigPct.toFixed(1)}% / {audit.smallPct.toFixed(1)}%</div>
						<p className="wg-sub">{audit.bigCount} Big · {audit.smallCount} Small (Binomial z = {audit.binomialZBigSmall})</p>
					</div>
					<div className="wg-card">
						<div className="wg-kicker">Digit Chi-Square (0–9)</div>
						<div className="wg-metric">{audit.chiSquareDigits}</div>
						<p className="wg-sub">Mean digit = {audit.digitMean.toFixed(2)} (Uniform exp = 4.50)</p>
					</div>
					<div className="wg-card">
						<div className="wg-kicker">Shannon Entropy</div>
						<div className="wg-metric">{audit.shannonEntropyBits} bits</div>
						<p className="wg-sub">
							{audit.entropyPct}% of max {Number(audit.maxEntropyBits).toFixed(2)} bits
						</p>
					</div>
				</section>
			)}

			{subtab === "distributions" && (
				<section className="wg-card" style={{ marginTop: 18 }}>
					<div className="wg-kicker">Digit (0–9) &amp; Colour Frequency Bars</div>
					<div className="wg-bars" style={{ marginTop: 12 }}>
						{audit.digitCounts.map((cnt, digit) => {
							const pct = audit.total > 0 ? (cnt / audit.total) * 100 : 0;
							return (
								<div key={digit} className="wg-bar-row">
									<span>#{digit}</span>
									<div className="wg-progress-track">
										<div className="wg-progress-fill" style={{ width: `${Math.min(100, pct * 3)}%` }} />
									</div>
									<span>{cnt} ({pct.toFixed(1)}%)</span>
								</div>
							);
						})}
					</div>
					<p className="wg-sub" style={{ marginTop: 12 }}>
						Colour Hits — Red: <strong>{audit.colorCounts.red}</strong> · Green:{" "}
						<strong>{audit.colorCounts.green}</strong> · Violet: <strong>{audit.colorCounts.violet}</strong>
					</p>
				</section>
			)}

			{subtab === "omission" && (
				<section className="wg-card" style={{ marginTop: 18 }}>
					<div className="wg-kicker">Digit Omission &amp; Gap Matrix (0–9)</div>
					<div style={{ overflowX: "auto", marginTop: 10 }}>
						<table className="wg-table">
							<thead>
								<tr>
									<th>Digit</th>
									<th>Hits</th>
									<th>Current Omission</th>
									<th>Mean Gap</th>
									<th>Max Gap</th>
								</tr>
							</thead>
							<tbody>
								{omissions.map((row) => (
									<tr key={row.digit}>
										<td>#{row.digit}</td>
										<td>{row.hits}</td>
										<td>{row.currentOmission}</td>
										<td>{row.meanGap}</td>
										<td>{row.maxGap}</td>
									</tr>
								))}
							</tbody>
						</table>
					</div>
				</section>
			)}

			{subtab === "sequences" && (
				<section className="wg-card" style={{ marginTop: 18 }}>
					<div className="wg-kicker">Runs &amp; 2×2 Big/Small Transition Matrix</div>
					<p className="wg-sub" style={{ marginTop: 6 }}>
						Total Runs: <strong>{seq.totalRuns}</strong> · Current Streak:{" "}
						<strong>{seq.currentStreak.label} × {seq.currentStreak.length}</strong> · Longest Big/Small:{" "}
						<strong>{seq.longestBigRun} / {seq.longestSmallRun}</strong>
					</p>
					<table className="wg-table" style={{ marginTop: 10, maxWidth: 420 }}>
						<thead>
							<tr>
								<th>From \ Next</th>
								<th>Big</th>
								<th>Small</th>
							</tr>
						</thead>
						<tbody>
							<tr>
								<td><strong>Big</strong></td>
								<td>{seq.transitionMatrix.bigToBig}</td>
								<td>{seq.transitionMatrix.bigToSmall}</td>
							</tr>
							<tr>
								<td><strong>Small</strong></td>
								<td>{seq.transitionMatrix.smallToBig}</td>
								<td>{seq.transitionMatrix.smallToSmall}</td>
							</tr>
						</tbody>
					</table>
				</section>
			)}

			{subtab === "detailed" && (
				<section className="wg-card" style={{ marginTop: 18 }}>
					<div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
						<div className="wg-kicker">Complete Raw Edge Sample &amp; CSV Export</div>
						<button type="button" className="wg-btn wg-btn-primary" onClick={downloadCsv}>
							Download Sample CSV
						</button>
					</div>
					<details className="wg-details" open style={{ marginTop: 12 }}>
						<summary>Full Unfiltered Research Metrics &amp; Draws JSON</summary>
						<pre className="wg-pre">
							{JSON.stringify({ audit, omissions, seq, draws }, null, 2)}
						</pre>
					</details>
				</section>
			)}
		</div>
	);
}
