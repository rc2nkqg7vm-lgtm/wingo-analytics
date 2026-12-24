import { Suspense, lazy, useEffect, useRef, useState } from "react";
import { CountdownRing } from "./components/CountdownRing.tsx";
import { GoalProgressBar } from "./components/GoalProgressBar.tsx";
import { LiveCommandHome, type PublicLivePayload, type SessionState } from "./components/LiveCommandHome.tsx";
import { StatisticalResearch } from "./components/StatisticalResearch.tsx";

const AdminConsole = lazy(() => import("./admin.tsx"));
const ObservatoryLab = lazy(() => import("./components/lab/ObservatoryLab.tsx"));

const LIVE_CACHE_KEY = "wingo:last_live_v1";

function readInitialLiveState(): { payload: PublicLivePayload; fromOfflineCache: boolean } {
	try {
		const el = document.getElementById("wingo-bootstrap");
		if (el && el.textContent) {
			const parsed = JSON.parse(el.textContent) as PublicLivePayload;
			if (parsed && typeof parsed === "object") {
				return { payload: parsed, fromOfflineCache: false };
			}
		}
	} catch {
		// fall back to localStorage cache cleanly
	}
	try {
		const cached = window.localStorage.getItem(LIVE_CACHE_KEY);
		if (cached) {
			const parsed = JSON.parse(cached) as PublicLivePayload;
			if (parsed && typeof parsed === "object") {
				return { payload: parsed, fromOfflineCache: true };
			}
		}
	} catch {
		// ignore corrupted storage
	}
	return { payload: {}, fromOfflineCache: false };
}

function normalizeClientWatchlist(rawInputs: string[]): string[] {
	const seenLower = new Set<string>();
	const out: string[] = [];
	for (const entry of rawInputs) {
		for (const part of String(entry).split(/[,;\n\r]+/)) {
			const clean = part.trim().replace(/\s+/g, " ");
			if (!clean) continue;
			const key = clean.toLowerCase();
			if (seenLower.has(key)) continue;
			seenLower.add(key);
			out.push(clean);
			if (out.length >= 20) return out;
		}
	}
	return out;
}

const TURNSTILE_SITEKEY =
	import.meta.env.VITE_TURNSTILE_SITEKEY || "0x4AAAAAAGhb-3UH-2dTGsQB";

declare global {
	interface Window {
		turnstile?: {
			render: (
				el: HTMLElement,
				opts: { sitekey: string; action: string; callback: (tok: string) => void },
			) => string;
			reset: (id?: string) => void;
		};
	}
}

async function loadFirebaseAuth() {
	const apiKey = import.meta.env.VITE_FIREBASE_API_KEY;
	const authDomain = import.meta.env.VITE_FIREBASE_AUTH_DOMAIN;
	const projectId = import.meta.env.VITE_FIREBASE_PROJECT_ID;
	if (!apiKey || !authDomain || !projectId) {
		return null;
	}
	const [{ getApps, initializeApp }, authMod] = await Promise.all([
		import("firebase/app"),
		import("firebase/auth"),
	]);
	const app = getApps().length
		? getApps()[0]
		: initializeApp({ apiKey, authDomain, projectId });
	return { auth: authMod.getAuth(app), authMod };
}

export function App() {
	const [initialLive] = useState(() => readInitialLiveState());
	const [live, setLive] = useState<PublicLivePayload>(initialLive.payload);
	const [isOfflineCache, setIsOfflineCache] = useState<boolean>(initialLive.fromOfflineCache);
	const [session, setSession] = useState<SessionState>({
		authenticated: false,
		role: "viewer",
		isAdmin: false,
		isPrivileged: false,
	});
	const [tab, setTab] = useState<"home" | "research" | "lab" | "watchlist" | "admin">(() =>
		window.location.pathname.startsWith("/admin") ? "admin" : "home",
	);
	const [email, setEmail] = useState("");
	const [password, setPassword] = useState("");
	const [turnstileToken, setTurnstileToken] = useState("");
	const [authNotice, setAuthNotice] = useState("");
	const [authProgressPct, setAuthProgressPct] = useState<number | null>(null);
	const [watchlist, setWatchlist] = useState<string[]>([]);
	const [rawWatchlistInput, setRawWatchlistInput] = useState<string>("");
	const [watchInput, setWatchInput] = useState("");
	const turnstileRef = useRef<HTMLDivElement | null>(null);
	const watchTurnstileRef = useRef<HTMLDivElement | null>(null);
	const turnstileWidgetIdRef = useRef<string | null>(null);

	function resetTurnstileWidget() {
		setTurnstileToken("");
		try {
			if (window.turnstile) {
				window.turnstile.reset(turnstileWidgetIdRef.current ?? undefined);
			}
		} catch {
			// ignore widget reset errors
		}
	}

	useEffect(() => {
		if (tab !== "watchlist") {
			return;
		}
		const targetEl = session.authenticated ? watchTurnstileRef.current : turnstileRef.current;
		const actionName = session.authenticated ? "watchlist" : "login";
		const mountWidget = () => {
			const el = session.authenticated ? watchTurnstileRef.current : turnstileRef.current;
			if (!el || !window.turnstile) return;
			el.innerHTML = "";
			setTurnstileToken("");
			turnstileWidgetIdRef.current = window.turnstile.render(el, {
				sitekey: TURNSTILE_SITEKEY,
				action: actionName,
				callback: (tok) => setTurnstileToken(tok),
			});
		};
		if (window.turnstile && targetEl) {
			mountWidget();
			return;
		}
		const existing = document.querySelector<HTMLScriptElement>(
			'script[src^="https://challenges.cloudflare.com/turnstile/"]',
		);
		let loadedScript: HTMLScriptElement | null = existing;
		if (!loadedScript) {
			const s = document.createElement("script");
			s.src = "https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit";
			s.async = true;
			s.defer = true;
			s.addEventListener("load", mountWidget);
			document.head.appendChild(s);
			loadedScript = s;
		} else {
			loadedScript.addEventListener("load", mountWidget);
		}
		return () => {
			loadedScript?.removeEventListener("load", mountWidget);
		};
	}, [tab, session.authenticated]);

	async function refreshLive() {
		try {
			const res = await fetch("/api/public/live");
			if (res.ok) {
				const payload = (await res.json()) as PublicLivePayload;
				setLive(payload);
				setIsOfflineCache(false);
				try {
					window.localStorage.setItem(LIVE_CACHE_KEY, JSON.stringify(payload));
				} catch {
					// ignore storage quota
				}
			}
		} catch {
			setIsOfflineCache(true);
		}
	}

	async function refreshAuth() {
		const res = await fetch("/api/auth/me", { credentials: "same-origin" });
		if (res.ok) {
			const info = (await res.json()) as SessionState;
			setSession(info);
			if (info.authenticated) {
				try {
					const wlRes = await fetch("/api/watchlist", { credentials: "same-origin" });
					if (wlRes.ok) {
						const wlData = (await wlRes.json()) as { items?: string[]; rawInput?: string };
						if (Array.isArray(wlData.items)) setWatchlist(wlData.items);
						if (typeof wlData.rawInput === "string") setRawWatchlistInput(wlData.rawInput);
					}
				} catch {
					// ignore watchlist preload failure
				}
			}
		}
	}

	useEffect(() => {
		const hasBootstrap = Boolean(document.getElementById("wingo-bootstrap")?.textContent);
		if (!hasBootstrap) {
			void refreshLive();
		}
		void refreshAuth();
		const pollId = window.setInterval(() => {
			if (document.visibilityState === "visible") {
				void refreshLive();
			}
		}, 3000);
		const onVis = () => {
			if (document.visibilityState === "visible") {
				void refreshLive();
			}
		};
		document.addEventListener("visibilitychange", onVis);
		const tickId = window.setInterval(() => {
			setLive((prev) => {
				const cur = prev.clock?.countdown_s;
				if (typeof cur !== "number" || cur <= 0) return prev;
				return {
					...prev,
					clock: {
						...prev.clock,
						countdown_s: cur - 1,
						phase: cur - 1 <= 0 ? "SETTLING" : cur - 1 <= 6 ? "LOCKING" : prev.clock?.phase || "OPEN",
					},
				};
			});
		}, 1000);
		return () => {
			window.clearInterval(pollId);
			window.clearInterval(tickId);
			document.removeEventListener("visibilitychange", onVis);
		};
	}, []);

	useEffect(() => {
		if (session.isPrivileged || session.isAdmin) {
			void import("./admin.tsx");
			void import("./components/AdminControlDecks.tsx");
		}
	}, [session.isPrivileged, session.isAdmin]);

	async function exchangeIdToken(idToken: string) {
		if (!turnstileToken) {
			setAuthProgressPct(null);
			setAuthNotice("Please complete the Cloudflare Turnstile check above, then click Sign In again.");
			return;
		}
		setAuthProgressPct(45);
		const res = await fetch("/api/auth/session", {
			method: "POST",
			credentials: "same-origin",
			headers: { "Content-Type": "application/json" },
			body: JSON.stringify({ idToken, turnstileToken }),
		});
		if (!res.ok) {
			let msg = `HTTP ${res.status}`;
			try {
				const errJson = (await res.json()) as { detail?: string };
				if (errJson.detail) msg = `${msg}: ${errJson.detail}`;
			} catch {
				// ignore non-json
			}
			setAuthProgressPct(null);
			setAuthNotice(`Sign-in rejected (${msg}).`);
			resetTurnstileWidget();
			return;
		}
		setAuthProgressPct(100);
		setAuthNotice("Signed in safely via HttpOnly session cookie.");
		resetTurnstileWidget();
		await refreshAuth();
		window.setTimeout(() => setAuthProgressPct(null), 500);
	}

	async function handleGoogleLogin() {
		const loaded = await loadFirebaseAuth();
		if (!loaded) {
			setAuthNotice("Firebase Web SDK config is not set in this environment.");
			return;
		}
		if (!turnstileToken) {
			setAuthNotice("Please wait for the Cloudflare Turnstile widget above to verify before signing in.");
			return;
		}
		setAuthProgressPct(10);
		try {
			const cred = await loaded.authMod.signInWithPopup(
				loaded.auth,
				new loaded.authMod.GoogleAuthProvider(),
			);
			setAuthProgressPct(35);
			const tok = await cred.user.getIdToken();
			await exchangeIdToken(tok);
		} catch (err) {
			setAuthProgressPct(null);
			const msg = err instanceof Error ? err.message : "Google Sign-In failed";
			setAuthNotice(msg);
		}
	}

	async function handleEmailLogin(e: React.FormEvent) {
		e.preventDefault();
		const loaded = await loadFirebaseAuth();
		if (!loaded) {
			setAuthNotice("Firebase Web SDK config is not set in this environment.");
			return;
		}
		if (!turnstileToken) {
			setAuthNotice("Please complete the Cloudflare Turnstile verification above first.");
			return;
		}
		setAuthProgressPct(10);
		try {
			const cred = await loaded.authMod.signInWithEmailAndPassword(loaded.auth, email, password);
			setAuthProgressPct(35);
			const tok = await cred.user.getIdToken();
			await exchangeIdToken(tok);
		} catch (err) {
			setAuthProgressPct(null);
			const msg = err instanceof Error ? err.message : "Email Sign-In failed";
			setAuthNotice(msg);
		}
	}

	async function handleLogout() {
		try {
			const loaded = await loadFirebaseAuth();
			if (loaded) await loaded.authMod.signOut(loaded.auth);
		} catch {
			// continue clearing server session cookie even if Firebase SDK signOut fails
		}
		try {
			await fetch("/api/auth/logout", { method: "POST", credentials: "same-origin" });
		} catch {
			// best effort logout
		}
		setSession({ authenticated: false, role: "viewer", isAdmin: false, isPrivileged: false });
		setWatchlist([]);
		setRawWatchlistInput("");
		setTab("home");
	}

	async function saveWatchlist() {
		const prevItems = watchlist;
		const prevRaw = rawWatchlistInput;
		const rawDraft = watchInput.trim();
		const nextItems = rawDraft ? normalizeClientWatchlist([...watchlist, rawDraft]) : watchlist;
		setWatchlist(nextItems);
		if (rawDraft) setRawWatchlistInput(rawDraft);
		setWatchInput("");
		try {
			const res = await fetch("/api/watchlist", {
				method: "POST",
				credentials: "same-origin",
				headers: { "Content-Type": "application/json" },
				body: JSON.stringify({ items: nextItems, rawInput: rawDraft || prevRaw, turnstileToken }),
			});
			if (res.ok) {
				const data = (await res.json()) as { items?: string[]; rawInput?: string };
				setWatchlist(data.items || nextItems);
				if (typeof data.rawInput === "string") setRawWatchlistInput(data.rawInput);
				setAuthNotice("");
			} else {
				setWatchlist(prevItems);
				setRawWatchlistInput(prevRaw);
				setWatchInput(rawDraft);
				setAuthNotice("Could not save watchlist note. Ensure Turnstile completed.");
			}
			resetTurnstileWidget();
		} catch {
			setWatchlist(prevItems);
			setRawWatchlistInput(prevRaw);
			setWatchInput(rawDraft);
			resetTurnstileWidget();
			setAuthNotice("Network error saving watchlist note.");
		}
	}

	async function clearWatchlist() {
		const prevItems = watchlist;
		const prevRaw = rawWatchlistInput;
		setWatchlist([]);
		setRawWatchlistInput("");
		try {
			const res = await fetch("/api/watchlist", {
				method: "DELETE",
				credentials: "same-origin",
			});
			if (res.ok) {
				setAuthNotice("Watchlist cleared from Edge KV.");
			} else {
				setWatchlist(prevItems);
				setRawWatchlistInput(prevRaw);
				setAuthNotice("Could not clear watchlist.");
			}
		} catch {
			setWatchlist(prevItems);
			setRawWatchlistInput(prevRaw);
			setAuthNotice("Network error clearing watchlist.");
		}
	}

	const next1 = live.next_1_summary;
	const countdownS = Math.max(0, Math.min(30, live.clock?.countdown_s ?? 0));
	const roundProgressRawPct = ((30 - countdownS) / 30) * 100;
	const privileged = Boolean(session.isPrivileged || session.isAdmin);
	const edgeFreshness = live.edge_freshness;
	const snapshotAge = edgeFreshness?.snapshot_age_s;
	const isStale = Boolean(edgeFreshness?.stale);
	const syncStatusClass = isOfflineCache
		? "wg-status-degraded"
		: isStale
			? "wg-status-stale"
			: "wg-status-live";
	const syncStatusLabel = isOfflineCache
		? "Offline Cached Snapshot"
		: isStale
			? `Stale Edge Snapshot${typeof snapshotAge === "number" ? ` · ${snapshotAge}s` : ""}`
			: "Live Edge Sync";

	return (
		<main className="wg-shell">
			<header className="wg-header">
				<div className="wg-header-brand">
					<CountdownRing
						countdownS={countdownS}
						totalS={30}
						phase={live.clock?.phase || "OPEN"}
					/>
					<div style={{ flex: "1 1 260px", minWidth: 0 }}>
						<div className="wg-header-badges">
							<span className="wg-badge">Cloudflare Edge · WinGo Command &amp; Research</span>
							<span className={`wg-status-pill ${syncStatusClass}`} role="status" aria-live="polite">
								<span className="wg-status-dot" aria-hidden="true" />
								{syncStatusLabel}
							</span>
						</div>
						<h1 className="wg-title">WinGo 30s Live AI Observatory</h1>
						<p className="wg-sub wg-tabular">
							Period {live.clock?.period || "-"} · Phase {live.clock?.phase || "OPEN"} ·{" "}
							{live.clock?.server_time_ist || "IST (UTC+05:30)"}
						</p>
						<GoalProgressBar
							valuePct={roundProgressRawPct}
							anchorPct={20}
							label="30s Round Cycle Progress"
						/>
					</div>
				</div>
				<nav className="wg-nav" aria-label="Primary sections">
					<button
						type="button"
						className={`wg-btn ${tab === "home" ? "wg-btn-primary" : ""}`}
						aria-current={tab === "home" ? "page" : undefined}
						onClick={() => setTab("home")}
					>
						Live AI Command Home
					</button>
					<button
						type="button"
						className={`wg-btn ${tab === "research" ? "wg-btn-primary" : ""}`}
						aria-current={tab === "research" ? "page" : undefined}
						onClick={() => setTab("research")}
					>
						Statistical Research
					</button>
					<button
						type="button"
						className={`wg-btn ${tab === "lab" ? "wg-btn-primary" : ""}`}
						aria-current={tab === "lab" ? "page" : undefined}
						onClick={() => setTab("lab")}
					>
						Observatory Lab
					</button>
					<button
						type="button"
						className={`wg-btn ${tab === "watchlist" ? "wg-btn-primary" : ""}`}
						aria-current={tab === "watchlist" ? "page" : undefined}
						onClick={() => setTab("watchlist")}
					>
						Watchlist &amp; Sign In
					</button>
					{privileged && (
						<button
							type="button"
							className={`wg-btn ${tab === "admin" ? "wg-btn-primary" : ""}`}
							aria-current={tab === "admin" ? "page" : undefined}
							onClick={() => setTab("admin")}
						>
							Owner / Operator Console
						</button>
					)}
					{session.authenticated && (
						<button type="button" className="wg-btn" onClick={() => void handleLogout()}>
							Sign Out
						</button>
					)}
				</nav>
			</header>

			{tab === "home" && (
				<LiveCommandHome
					live={live}
					session={session}
					isOfflineCache={isOfflineCache}
					onGoToWatchlist={() => setTab("watchlist")}
					onGoToResearch={() => setTab("research")}
				/>
			)}

			{tab === "research" && <StatisticalResearch live={live} session={session} />}

			{tab === "lab" && (
				<Suspense fallback={<div className="wg-card" style={{ marginTop: 20 }}>Loading Observatory Lab...</div>}>
					<ObservatoryLab live={live} />
				</Suspense>
			)}

			{tab === "watchlist" && (
				<section className="wg-card" style={{ marginTop: 18 }}>
					<div className="wg-kicker">Firebase Auth + Turnstile Session</div>
					{!session.authenticated ? (
						<form onSubmit={(e) => void handleEmailLogin(e)} style={{ maxWidth: 420 }}>
							<p className="wg-sub">Sign in for personal watchlists or Owner Admin unlock.</p>
							<label>
								Email
								<input
									className="wg-input"
									type="email"
									value={email}
									onChange={(e) => setEmail(e.target.value)}
									required
								/>
							</label>
							<label>
								Password
								<input
									className="wg-input"
									type="password"
									value={password}
									onChange={(e) => setPassword(e.target.value)}
									required
								/>
							</label>
							<div style={{ margin: "10px 0" }}>
								<div ref={turnstileRef} />
							</div>
							<div style={{ display: "flex", gap: 10 }}>
								<button type="submit" className="wg-btn wg-btn-primary">
									Sign In (Email)
								</button>
								<button type="button" className="wg-btn" onClick={() => void handleGoogleLogin()}>
									Sign In with Google
								</button>
							</div>
							{authProgressPct !== null && (
								<div style={{ marginTop: 10 }}>
									<GoalProgressBar
										valuePct={authProgressPct}
										anchorPct={28}
										label="Edge Authentication Progress"
									/>
								</div>
							)}
							{authNotice && (
								<p className="wg-sub" role="status" aria-live="polite" style={{ marginTop: 10 }}>
									{authNotice}
								</p>
							)}
						</form>
					) : (
						<div>
							<p className="wg-sub">Signed in as {session.email}</p>
							<div style={{ margin: "10px 0" }}>
								<div ref={watchTurnstileRef} />
							</div>
							{next1?.target_period && (
								<div style={{ marginBottom: 8 }}>
									<button
										type="button"
										className="wg-btn"
										onClick={() =>
											setWatchInput(
												`${next1.target_period} · ${next1.predicted_size || ""} (${next1.predicted_color || ""})`,
											)
										}
									>
										Pin Current Call ({next1.target_period} · {next1.predicted_size})
									</button>
								</div>
							)}
							<div className="wg-watchlist-row">
								<input
									className="wg-input"
									style={{ margin: 0 }}
									aria-label="Add watchlist note or channel (supports comma-separated paste)"
									placeholder="Paste or type notes (comma-separated allowed)..."
									value={watchInput}
									onChange={(e) => setWatchInput(e.target.value)}
								/>
								<button type="button" className="wg-btn wg-btn-primary" onClick={() => void saveWatchlist()}>
									Save
								</button>
								{watchlist.length > 0 && (
									<button type="button" className="wg-btn" onClick={() => void clearWatchlist()}>
										Clear All
									</button>
								)}
							</div>
							{authNotice && (
								<p className="wg-sub" role="status" aria-live="polite" style={{ marginTop: 8 }}>
									{authNotice}
								</p>
							)}
							<ul>
								{watchlist.map((item) => (
									<li key={item}>{item}</li>
								))}
							</ul>
							{(rawWatchlistInput || watchlist.length > 0) && (
								<details className="wg-details">
									<summary>Show Raw Input &amp; Cleaning Details</summary>
									<pre className="wg-pre">
										{JSON.stringify({ rawInput: rawWatchlistInput || null, cleanedItems: watchlist }, null, 2)}
									</pre>
								</details>
							)}
						</div>
					)}
				</section>
			)}

			{tab === "admin" && privileged && (
				<Suspense fallback={<div className="wg-card">Loading Owner Console...</div>}>
					<AdminConsole />
				</Suspense>
			)}
		</main>
	);
}
