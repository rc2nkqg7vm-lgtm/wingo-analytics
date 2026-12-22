import { useEffect, useState } from "react";
import { GoalProgressBar } from "./GoalProgressBar.tsx";
import { normalizeForecastSnapshot, type RawForecastPayload } from "../lib/forecastNormalizer.ts";

export type HomeSubpage = "cockpit" | "bead_road" | "calibration" | "gpu_radar" | "strategy";

interface AdminOverview {
	trainer?: {
		is_running?: boolean;
		is_training_now?: boolean;
		gpu_mode?: string;
		devices?: string;
		cycle_count?: number;
		total_parameters?: number;
		last_trained_ist?: string;
	};
	processes?: Record<string, { alive?: boolean; status?: string; pid?: number }>;
}

interface TelegramStatus {
	enabled?: boolean;
	mode?: string;
	channel_title?: string;
	endpoints_count?: number;
	last_dispatched_period?: string;
	bot_handle?: string;
}

interface NotificationAlert {
	alert_id?: string;
	severity?: string;
	title?: string;
	message?: string;
	acknowledged?: boolean;
	created_at?: string;
}

interface AdminControlDecksProps {
	section: HomeSubpage;
	roleLabel: string;
}

export default function AdminControlDecks({ section, roleLabel }: AdminControlDecksProps) {
	const [overview, setOverview] = useState<AdminOverview | null>(null);
	const [forecast, setForecast] = useState<RawForecastPayload | null>(null);
	const [tgStatus, setTgStatus] = useState<TelegramStatus | null>(null);
	const [alerts, setAlerts] = useState<NotificationAlert[]>([]);
	const [autoLearn, setAutoLearn] = useState<boolean>(true);
	const [statusMsg, setStatusMsg] = useState<string>("Syncing Owner/Operator/Admin origin telemetry...");
	const [busyPct, setBusyPct] = useState<number | null>(null);
	const [lastActionJson, setLastActionJson] = useState<unknown>(null);

	async function loadPrivilegedState() {
		try {
			const [ovRes, fcRes, tgRes, alRes, pmRes] = await Promise.all([
				fetch("/api/admin/overview", { credentials: "same-origin" }),
				fetch("/api/admin/forecast", { credentials: "same-origin" }),
				fetch("/api/admin/telegram/status", { credentials: "same-origin" }),
				fetch("/api/admin/notifications", { credentials: "same-origin" }),
				fetch("/api/admin/parameters", { credentials: "same-origin" }),
			]);
			if (!ovRes.ok) {
				let detail = `Origin unavailable (HTTP ${ovRes.status})`;
				try {
					const errJ = (await ovRes.json()) as { detail?: string };
					if (errJ.detail) detail = errJ.detail;
				} catch {
					// ignore non-json
				}
				setStatusMsg(detail);
				return;
			}
			setOverview((await ovRes.json()) as AdminOverview);
			if (fcRes.ok) setForecast((await fcRes.json()) as RawForecastPayload);
			if (tgRes.ok) setTgStatus((await tgRes.json()) as TelegramStatus);
			if (alRes.ok) {
				const aData = (await alRes.json()) as { alerts?: NotificationAlert[] };
				setAlerts(aData.alerts || []);
			}
			if (pmRes.ok) {
				const pData = (await pmRes.json()) as {
					values?:
						| Array<{ group?: string; key?: string; value?: unknown }>
						| { mlops?: { auto_train_live?: boolean } };
				};
				if (Array.isArray(pData.values)) {
					const row = pData.values.find(
						(item) => item.group === "mlops" && item.key === "auto_train_live",
					);
					if (row && typeof row.value === "boolean") {
						setAutoLearn(row.value);
					}
				} else if (typeof pData.values?.mlops?.auto_train_live === "boolean") {
					setAutoLearn(pData.values.mlops.auto_train_live);
				}
			}
			setStatusMsg(`Privileged ${roleLabel.toUpperCase()} link active over Cloudflare Tunnel.`);
		} catch {
			setStatusMsg("Could not reach privileged origin gateway.");
		}
	}

	async function runPrivilegedPost(endpoint: string, body: unknown, label: string) {
		setStatusMsg(`${label}...`);
		setBusyPct(15);
		const timer = window.setTimeout(() => setBusyPct((p) => (p !== null ? Math.max(p, 78) : null)), 500);
		try {
			const res = await fetch(endpoint, {
				method: "POST",
				credentials: "same-origin",
				headers: { "Content-Type": "application/json" },
				body: JSON.stringify(body),
			});
			window.clearTimeout(timer);
			const text = await res.text();
			let parsed: unknown = text;
			try {
				parsed = JSON.parse(text);
			} catch {
				// keep text
			}
			setLastActionJson(parsed);
			if (res.ok) {
				setBusyPct(100);
				const obj =
					typeof parsed === "object" && parsed !== null
						? (parsed as {
								degraded?: boolean;
								applied?: boolean;
								ok?: boolean;
								degraded_reason?: string;
								applied_scope?: string;
							})
						: null;
				if (obj && (obj.degraded === true || obj.applied === false || obj.ok === false)) {
					const reason = obj.degraded_reason || "origin reported degraded state";
					const scopeNote =
						obj.applied_scope === "in_memory_only" || obj.applied === false
							? " (local flag only)"
							: "";
					setStatusMsg(`${label} degraded: ${reason}${scopeNote}`);
				} else {
					setStatusMsg(`${label} completed.`);
				}
				await loadPrivilegedState();
				window.setTimeout(() => setBusyPct(null), 500);
			} else {
				setBusyPct(null);
				const detail =
					typeof parsed === "object" && parsed !== null && "detail" in parsed
						? String((parsed as { detail?: string }).detail)
						: `HTTP ${res.status}`;
				setStatusMsg(`${label} failed: ${detail}`);
			}
		} catch {
			window.clearTimeout(timer);
			setBusyPct(null);
			setStatusMsg(`Network error running ${label}.`);
		}
	}

	useEffect(() => {
		void loadPrivilegedState();
	}, []);

	const trainer = overview?.trainer;
	const normalizedFc = normalizeForecastSnapshot(forecast);
	const horizons = normalizedFc.horizons;
	const reg = normalizedFc.regimeInfo;
	const cb = normalizedFc.circuitBreaker;

	const lastActionObj =
		typeof lastActionJson === "object" && lastActionJson !== null
			? (lastActionJson as {
					degraded?: boolean;
					applied?: boolean;
					ok?: boolean;
					degraded_reason?: string;
				})
			: null;
	const degradedReasons: string[] = [];
	if (normalizedFc.provenance?.degraded) {
		degradedReasons.push(
			`Forecast fallback (${normalizedFc.provenance.source}): ${normalizedFc.provenance.degradedReason || "CUDA sidecar unavailable"}`,
		);
	}
	if (overview !== null && !overview.trainer) {
		degradedReasons.push("Trainer telemetry missing from origin overview payload.");
	}
	if (
		lastActionObj &&
		(lastActionObj.degraded === true || lastActionObj.applied === false || lastActionObj.ok === false)
	) {
		degradedReasons.push(
			`Last action degraded: ${lastActionObj.degraded_reason || "not persisted/dispatched"}`,
		);
	}

	return (
		<div style={{ marginTop: 18 }}>
			{degradedReasons.length > 0 && (
				<div className="wg-degraded-banner" role="alert">
					<span className="wg-status-pill wg-status-degraded">Degraded Mode</span>
					<span>{degradedReasons.join(" · ")}</span>
				</div>
			)}
			{busyPct !== null && (
				<div className="wg-card" style={{ marginBottom: 14 }}>
					<GoalProgressBar valuePct={busyPct} anchorPct={28} label="Operator Command Execution" />
				</div>
			)}

			{section === "cockpit" && (
				<>
					<section className="wg-card" style={{ marginBottom: 16 }}>
						<div className="wg-kicker">Continuous AI / ML / GPU Control Deck ({roleLabel})</div>
						<h3 style={{ margin: "6px 0" }}>RTX GPU Learning &amp; Live Engine Controls</h3>
						<p className="wg-sub" role="status" aria-live="polite">{statusMsg}</p>
						{trainer && (
							<p className="wg-sub" style={{ marginTop: 6 }}>
								Status: <strong>{trainer.is_running ? "CONTINUOUS ACTIVE" : "ON-DEMAND READY"}</strong> ·
								Devices: <code>{trainer.devices || "RTX CUDA"}</code> ·
								Cycles: <strong>{trainer.cycle_count ?? 0}</strong> ·
								Params: <strong>{(trainer.total_parameters ?? 0).toLocaleString()}</strong> ·
								Last Trained: <strong>{trainer.last_trained_ist || "-"}</strong>
							</p>
						)}
						<div className="wg-btn-row" style={{ marginTop: 12 }}>
							<button
								type="button"
								className="wg-btn wg-btn-primary"
								disabled={Boolean(trainer?.is_running)}
								onClick={() =>
									void runPrivilegedPost(
										"/api/admin/training/start",
										{ gpu_mode: "default", auto_learn: true, prefer_gpu: true, run_immediate: true },
										"Start AI Learning",
									)
								}
							>
								Start AI Learning
							</button>
							<button
								type="button"
								className="wg-btn"
								disabled={!trainer?.is_running && !trainer?.is_training_now}
								onClick={() => void runPrivilegedPost("/api/admin/training/stop", {}, "Stop Learning")}
							>
								Stop Learning
							</button>
							<button
								type="button"
								className="wg-btn"
								onClick={() =>
									void runPrivilegedPost(
										"/api/admin/training/trigger",
										{ gpu_mode: "default", prefer_gpu: true },
										"Train & Predict",
									)
								}
							>
								Train &amp; Predict
							</button>
							<button
								type="button"
								className="wg-btn"
								onClick={() => void runPrivilegedPost("/api/admin/ingestion/sync", {}, "Sync Live Feed")}
							>
								Sync Live Feed
							</button>
							<button
								type="button"
								className="wg-btn"
								onClick={() =>
									void runPrivilegedPost(
										"/api/admin/parameters",
										{ group: "mlops", key: "auto_train_live", value: !autoLearn, reason: "cloudflare_deck" },
										`Auto-Learn ${!autoLearn ? "ON" : "OFF"}`,
									)
								}
							>
								Auto-Learn Live: {autoLearn ? "ON" : "OFF"}
							</button>
							<button type="button" className="wg-btn" onClick={() => void loadPrivilegedState()}>
								Refresh Telemetry
							</button>
						</div>
					</section>

					<section className="wg-card" style={{ marginBottom: 16 }}>
						<div className="wg-kicker">Live Telegram Continuous Broadcast Control Deck ({roleLabel})</div>
						<h3 style={{ margin: "6px 0" }}>
							{tgStatus?.enabled ? "LIVE BROADCAST ACTIVE" : "LIVE BROADCAST PAUSED"} ·{" "}
							{tgStatus?.mode === "sniper_only" ? "Sniper Only" : "Continuous (Every 30s Draw)"}
						</h3>
						<p className="wg-sub">
							Channel: <strong>{tgStatus?.channel_title || "WinGo Live Signals"}</strong> ·
							Endpoints: <strong>{tgStatus?.endpoints_count ?? 0}</strong> ·
							Bot: <strong>{tgStatus?.bot_handle || "@MyWinGoSniperBot"}</strong> ·
							Last Alerted: <strong>{tgStatus?.last_dispatched_period || "Awaiting Draw"}</strong>
						</p>
						<div className="wg-btn-row" style={{ marginTop: 12 }}>
							<button
								type="button"
								className={`wg-btn ${!tgStatus?.enabled ? "wg-btn-primary" : ""}`}
								onClick={() =>
									void runPrivilegedPost(
										"/api/admin/telegram/toggle",
										{ enabled: !tgStatus?.enabled },
										tgStatus?.enabled ? "Turn Live Telegram OFF" : "Turn Live Telegram ON",
									)
								}
							>
								{tgStatus?.enabled ? "Turn Live Telegram OFF" : "Turn Live Telegram ON"}
							</button>
							<button
								type="button"
								className="wg-btn"
								onClick={() =>
									void runPrivilegedPost(
										"/api/admin/telegram/mode",
										{ mode: tgStatus?.mode === "sniper_only" ? "continuous" : "sniper_only" },
										"Switch Broadcast Mode",
									)
								}
							>
								Switch to {tgStatus?.mode === "sniper_only" ? "Continuous" : "Sniper Only"}
							</button>
							<button
								type="button"
								className="wg-btn"
								onClick={() => void runPrivilegedPost("/api/admin/telegram/test", {}, "Send Test Alert")}
							>
								Send Test Alert Now
							</button>
							<a
								href="https://t.me/MyWinGoSniperBot"
								target="_blank"
								rel="noopener noreferrer"
								className="wg-btn"
								style={{ textDecoration: "none" }}
							>
								Open Bot Chat
							</a>
						</div>
						{alerts.length > 0 && (
							<div style={{ marginTop: 12 }}>
								<div className="wg-kicker">Recent Operations Alerts</div>
								<ul style={{ margin: "6px 0", paddingLeft: 18 }}>
									{alerts.slice(0, 5).map((a) => (
										<li key={String(a.alert_id || a.title)} style={{ marginBottom: 4, fontSize: 13 }}>
											<strong>[{a.severity || "INFO"}]</strong> {a.title || a.message}{" "}
											{!a.acknowledged && a.alert_id && (
												<button
													type="button"
													className="wg-btn"
													style={{ padding: "2px 8px", fontSize: 11, marginLeft: 6 }}
													onClick={() =>
														void runPrivilegedPost(
															"/api/admin/notifications/ack",
															{ alert_id: a.alert_id },
															"Acknowledge Alert",
														)
													}
												>
													Ack
												</button>
											)}
										</li>
									))}
								</ul>
							</div>
						)}
					</section>
				</>
			)}

			{section === "calibration" && horizons.length > 0 && (
				<section className="wg-card" style={{ marginBottom: 16 }}>
					<div className="wg-kicker">Privileged 10-Horizon Tensor Rollout Matrix</div>
					<div style={{ overflowX: "auto", marginTop: 10 }}>
						<table className="wg-table">
							<thead>
								<tr>
									<th>Horizon</th>
									<th>Period</th>
									<th>Digit</th>
									<th>Size</th>
									<th>Color</th>
									<th>Confidence</th>
								</tr>
							</thead>
							<tbody>
								{horizons.slice(0, 10).map((h, i) => (
									<tr key={`${h.period || i}`}>
										<td>{h.horizonLabel}</td>
										<td>{h.period}</td>
										<td>{h.predictedDigit ?? "-"}</td>
										<td>{h.sizeLabel}</td>
										<td>{h.colorLabel}</td>
										<td>{typeof h.confidenceVal === "number" ? `${(h.confidenceVal * 100).toFixed(1)}%` : "-"}</td>
									</tr>
								))}
							</tbody>
						</table>
					</div>
				</section>
			)}

			{section === "gpu_radar" && reg && (
				<section className="wg-card" style={{ marginBottom: 16 }}>
					<div className="wg-kicker">Privileged Latent Regime &amp; Hardware Attractor</div>
					<div className="wg-grid">
						<div className="wg-card">
							<div className="wg-kicker">Active Regime</div>
							<div className="wg-metric" style={{ fontSize: 20 }}>{reg.regime || "DIFFUSION"}</div>
						</div>
						<div className="wg-card">
							<div className="wg-kicker">Momentum / Alternation / Diffusion</div>
							<div className="wg-metric" style={{ fontSize: 18 }}>
								{Math.round((reg.p_momentum ?? 0.33) * 100)}% /{" "}
								{Math.round((reg.p_alternation ?? 0.33) * 100)}% /{" "}
								{Math.round((reg.p_diffusion ?? 0.34) * 100)}%
							</div>
						</div>
					</div>
				</section>
			)}

			{section === "strategy" && (
				<section className="wg-card" style={{ marginBottom: 16 }}>
					<div className="wg-kicker">Privileged Sniper Strategy &amp; Risk Guard</div>
					{cb?.is_tripped && (
						<p className="wg-sub" style={{ color: "#991b1b", fontWeight: 700, marginTop: 6 }}>
							CAPITAL PRESERVED (STANDBY): {cb.reason || "Circuit breaker active"}
						</p>
					)}
					<p className="wg-sub" style={{ marginTop: 6 }}>
						Sniper Stake Directive: <strong>{normalizedFc.stakeDirective}</strong> ·{" "}
						Dual-Leg Hedge: <strong>{normalizedFc.hedgeHeadline}</strong>
					</p>
				</section>
			)}

			<details className="wg-details">
				<summary>Show All Detailed Origin Telemetry &amp; Action Logs</summary>
				<pre className="wg-pre">
					{JSON.stringify({ overview, tgStatus, forecast, alertsCount: alerts.length, lastActionJson }, null, 2)}
				</pre>
			</details>
		</div>
	);
}
