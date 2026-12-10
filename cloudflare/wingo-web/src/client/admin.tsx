import { useEffect, useState } from "react";
import { GoalProgressBar } from "./components/GoalProgressBar.tsx";

interface AdminOverview {
	trainer?: {
		is_running?: boolean;
		gpu_mode?: string;
		devices?: string;
		cycle_count?: number;
		last_trained_ist?: string;
	};
	processes?: Record<string, unknown>;
}

export default function AdminConsole() {
	const [overview, setOverview] = useState<AdminOverview | null>(null);
	const [statusMsg, setStatusMsg] = useState<string>("Loading Owner telemetry...");
	const [trainProgressPct, setTrainProgressPct] = useState<number | null>(null);
	const [lastTriggerRaw, setLastTriggerRaw] = useState<unknown>(null);

	async function loadOverview() {
		try {
			const res = await fetch("/api/admin/overview", { credentials: "same-origin" });
			if (!res.ok) {
				let detail = `HTTP ${res.status}`;
				try {
					const j = (await res.json()) as { detail?: string };
					if (j.detail) detail = j.detail;
				} catch {
					// ignore non-json
				}
				setStatusMsg(detail);
				return;
			}
			const data = (await res.json()) as AdminOverview;
			setOverview(data);
			setStatusMsg("Connected over Zero-Trust Cloudflare Tunnel.");
		} catch {
			setStatusMsg("Could not reach Owner admin gateway.");
		}
	}

	async function triggerTrain() {
		setStatusMsg("Dispatching remote RTX training cycle...");
		setTrainProgressPct(10);
		const stage1 = window.setTimeout(() => setTrainProgressPct((p) => (p !== null ? Math.max(p, 52) : null)), 350);
		const stage2 = window.setTimeout(() => setTrainProgressPct((p) => (p !== null ? Math.max(p, 84) : null)), 1400);
		try {
			const res = await fetch("/api/admin/training/trigger", {
				method: "POST",
				credentials: "same-origin",
				headers: { "Content-Type": "application/json" },
				body: JSON.stringify({ gpu_mode: "default", prefer_gpu: true }),
			});
			window.clearTimeout(stage1);
			window.clearTimeout(stage2);
			if (res.ok) {
				try {
					setLastTriggerRaw(await res.json());
				} catch {
					setLastTriggerRaw(null);
				}
				setTrainProgressPct(100);
				setStatusMsg("Training cycle triggered cleanly.");
				await loadOverview();
				window.setTimeout(() => setTrainProgressPct(null), 600);
			} else {
				let detail = `Trigger blocked (HTTP ${res.status}).`;
				try {
					const j = (await res.json()) as { detail?: string };
					if (j.detail) detail = j.detail;
				} catch {
					// ignore non-json
				}
				setTrainProgressPct(null);
				setStatusMsg(detail);
			}
		} catch {
			window.clearTimeout(stage1);
			window.clearTimeout(stage2);
			setTrainProgressPct(null);
			setStatusMsg("Network error triggering remote RTX cycle.");
		}
	}

	useEffect(() => {
		void loadOverview();
	}, []);

	return (
		<section className="wg-card" style={{ marginTop: 18 }}>
			<div className="wg-kicker">Owner Zero-Trust Console</div>
			<h2 style={{ margin: "6px 0" }}>Private RTX GPU &amp; Trainer Control</h2>
			<p className="wg-sub" role="status" aria-live="polite">{statusMsg}</p>
			{trainProgressPct !== null && (
				<div style={{ marginTop: 10 }}>
					<GoalProgressBar
						valuePct={trainProgressPct}
						anchorPct={28}
						label="Remote RTX GPU Execution"
					/>
				</div>
			)}
			<div style={{ display: "flex", gap: 10, marginTop: 12, flexWrap: "wrap" }}>
				<button type="button" className="wg-btn" onClick={() => void loadOverview()}>
					Refresh Status
				</button>
				<button type="button" className="wg-btn wg-btn-primary" onClick={() => void triggerTrain()}>
					Trigger Live Train &amp; Predict
				</button>
			</div>
			{overview?.trainer && (
				<div className="wg-grid">
					<div className="wg-card">
						<div className="wg-kicker">Compute Devices</div>
						<div className="wg-metric" style={{ fontSize: 18 }}>
							{overview.trainer.devices || "RTX CUDA"}
						</div>
					</div>
					<div className="wg-card">
						<div className="wg-kicker">Trainer Cycles</div>
						<div className="wg-metric">{overview.trainer.cycle_count ?? 0}</div>
					</div>
					<div className="wg-card">
						<div className="wg-kicker">Last Trained (IST)</div>
						<div className="wg-metric" style={{ fontSize: 16 }}>
							{overview.trainer.last_trained_ist || "-"}
						</div>
					</div>
				</div>
			)}
			{Boolean(overview || lastTriggerRaw) && (
				<details className="wg-details" style={{ marginTop: 14 }}>
					<summary>Show Full Raw Origin Telemetry &amp; Trigger Response</summary>
					<pre className="wg-pre">
						{JSON.stringify({ overview, lastTriggerRaw }, null, 2)}
					</pre>
				</details>
			)}
		</section>
	);
}
