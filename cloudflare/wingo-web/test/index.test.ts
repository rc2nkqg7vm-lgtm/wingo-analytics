import { env, SELF } from "cloudflare:test";
import { exportJWK, generateKeyPair, SignJWT } from "jose";
import { expect, it, vi } from "vite-plus/test";

async function signHmac(body: string, secret: string, tsSec: number): Promise<string> {
	const enc = new TextEncoder();
	const key = await crypto.subtle.importKey(
		"raw",
		enc.encode(secret),
		{ name: "HMAC", hash: "SHA-256" },
		false,
		["sign"],
	);
	const sig = new Uint8Array(await crypto.subtle.sign("HMAC", key, enc.encode(`${tsSec}.${body}`)));
	let hex = "";
	for (const b of sig) {
		hex += b.toString(16).padStart(2, "0");
	}
	return `t=${tsSec},v1=${hex}`;
}

it("blocks scanner paths and backend API internals fail-closed", async () => {
	for (const path of ["/docs", "/openapi.json", "/metrics", "/api/v1/system/kill", "/.env", "/.git/config", "/api/unknown"]) {
		const res = await SELF.fetch(`https://example.com${path}`);
		expect(res.status).toBe(404);
		expect(res.headers.get("X-Frame-Options")).toBe("DENY");
		expect(res.headers.get("X-Content-Type-Options")).toBe("nosniff");
	}
});

it("serves sanitized public live signal from KV after signed HMAC publish", async () => {
	const emptyRes = await SELF.fetch("https://example.com/api/public/live");
	expect(emptyRes.status).toBe(200);
	expect(emptyRes.headers.get("X-WinGo-Snapshot-Stale")).toBe("true");
	const emptyJson = (await emptyRes.json()) as {
		status?: string;
		edge_freshness?: { stale?: boolean; stale_threshold_s?: number; snapshot_age_s?: number | null };
	};
	expect(emptyJson.status).toBe("awaiting_snapshot");
	expect(emptyJson.edge_freshness?.stale).toBe(true);
	expect(emptyJson.edge_freshness?.stale_threshold_s).toBe(45);
	expect(emptyJson.edge_freshness?.snapshot_age_s).toBeNull();

	const payload = JSON.stringify({
		schema_version: 1,
		generated_at_ist: "2026-12-05 23:30:00 IST",
		timezone: "IST (UTC+05:30)",
		clock: { period: "20261205100050123", countdown_s: 21, phase: "OPEN", server_time_ist: "2026-12-05 23:30:09 IST" },
		recent_draws: [{ period: "20261205100050122", number: 8, big_small: "Big", color: "Red" }],
		next_1_summary: { target_period: "20261205100050123", predicted_size: "Big", predicted_color: "Red", top3_digits: [8, 6, 9], conviction_tier: "SNIPER" },
		scorecard: { total_audited: 100, size_accuracy_pct: 55.0, color_accuracy_pct: 42.0, top3_accuracy_pct: 34.0, recent_chips: [] },
	});

	// Untrusted publisher -> 403
	const badPub = await SELF.fetch("https://example.com/internal/publish", {
		method: "POST",
		body: payload,
		headers: { "X-WinGo-Signature": "t=1,v1=" + "0".repeat(64) },
	});
	expect(badPub.status).toBe(403);

	// Valid HMAC -> 200 and served via GET /api/public/live
	const secret = env.EDGE_HMAC_SECRET || "dev-hmac-secret-replace-in-prod";
	const sig = await signHmac(payload, secret, Math.floor(Date.now() / 1000));
	const goodPub = await SELF.fetch("https://example.com/internal/publish", {
		method: "POST",
		body: payload,
		headers: { "X-WinGo-Signature": sig },
	});
	expect(goodPub.status).toBe(200);

	const liveRes = await SELF.fetch("https://example.com/api/public/live");
	expect(liveRes.status).toBe(200);
	expect(liveRes.headers.get("X-WinGo-Snapshot-Stale")).toBe("false");
	expect(Number(liveRes.headers.get("X-WinGo-Snapshot-Age-S"))).toBeGreaterThanOrEqual(0);
	const liveJson = (await liveRes.json()) as {
		next_1_summary?: { predicted_size?: string };
		edge_freshness?: { stale?: boolean; stale_threshold_s?: number; snapshot_age_s?: number | null };
	};
	expect(liveJson.next_1_summary?.predicted_size).toBe("Big");
	expect(liveJson.edge_freshness?.stale).toBe(false);
	expect(liveJson.edge_freshness?.stale_threshold_s).toBe(45);
	expect(typeof liveJson.edge_freshness?.snapshot_age_s).toBe("number");
});

it("denies anonymous consumers from admin routes and Turnstile-protected auth without tokens", async () => {
	const adminRes = await SELF.fetch("https://example.com/api/admin/overview");
	expect(adminRes.status).toBe(403);

	const wlRes = await SELF.fetch("https://example.com/api/watchlist");
	expect(wlRes.status).toBe(401);

	const noOriginAuth = await SELF.fetch("https://example.com/api/auth/session", {
		method: "POST",
		body: JSON.stringify({ idToken: "fake", turnstileToken: "" }),
	});
	expect(noOriginAuth.status).toBe(403);

	const sameOriginNoTurnstile = await SELF.fetch("https://example.com/api/auth/session", {
		method: "POST",
		headers: { Origin: "https://example.com", "Content-Type": "application/json" },
		body: JSON.stringify({ idToken: "fake", turnstileToken: "" }),
	});
	expect([403, 503]).toContain(sameOriginNoTurnstile.status);
});

it("injects strict CSP nonce and security headers on root SPA HTML", async () => {
	const res = await SELF.fetch("https://example.com/");
	expect(res.status).toBe(200);
	const csp = res.headers.get("Content-Security-Policy") || "";
	expect(csp).toContain("object-src 'none'");
	expect(csp).toContain("frame-ancestors 'none'");
	expect(csp).toContain("'nonce-");
	expect(res.headers.get("Strict-Transport-Security")).toContain("max-age=31536000");
	expect(res.headers.get("X-Correlation-ID")).toBeTruthy();
});

it("exposes lightweight /api/health and enforces auth on DELETE /api/watchlist", async () => {
	const healthBefore = await SELF.fetch("https://example.com/api/health");
	expect(healthBefore.status).toBe(200);
	expect(healthBefore.headers.get("X-Correlation-ID")).toBeTruthy();
	const hb = (await healthBefore.json()) as { ok?: boolean; timezone?: string };
	expect(hb.ok).toBe(true);
	expect(hb.timezone).toBe("IST (UTC+05:30)");

	const delAnon = await SELF.fetch("https://example.com/api/watchlist", {
		method: "DELETE",
		headers: { Origin: "https://example.com" },
	});
	expect(delAnon.status).toBe(401);
});

it("embeds XSS-safe inline snapshot bootstrap into root HTML for 0ms first paint", async () => {
	const xssPayload = JSON.stringify({
		schema_version: 1,
		generated_at_ist: "2026-12-10 08:25:00 IST",
		timezone: "IST (UTC+05:30)",
		clock: {
			period: "</script><script>alert(1)</script>",
			countdown_s: 19,
			phase: "OPEN",
			server_time_ist: "08:25:00 IST",
		},
		recent_draws: [{ period: "20261210100050100", number: 4, big_small: "Small", color: "Red" }],
		next_1_summary: null,
		scorecard: {
			total_audited: 10,
			size_accuracy_pct: 60.0,
			color_accuracy_pct: 50.0,
			top3_accuracy_pct: 30.0,
			recent_chips: [],
		},
	});
	const secret = env.EDGE_HMAC_SECRET || "dev-hmac-secret-replace-in-prod";
	const sig = await signHmac(xssPayload, secret, Math.floor(Date.now() / 1000));
	const pubRes = await SELF.fetch("https://example.com/internal/publish", {
		method: "POST",
		body: xssPayload,
		headers: { "X-WinGo-Signature": sig },
	});
	expect(pubRes.status).toBe(200);

	const htmlRes = await SELF.fetch("https://example.com/");
	expect(htmlRes.status).toBe(200);
	const html = await htmlRes.text();
	expect(html).toContain('id="wingo-bootstrap"');
	expect(html).toContain('"edge_freshness"');
	expect(html).not.toContain("</script><script>alert(1)");
	expect(html).toContain("\\u003c/script\\u003e");
});

it("normalizes messy comma/semicolon/newline watchlist pastes cleanly", async () => {
	const { normalizeWatchlistItems } = await import("../src/index.ts");
	const cleaned = normalizeWatchlistItems([" wingo_30s , Big   streak ; WINGO_30S\n#7 "]);
	expect(cleaned).toEqual(["wingo_30s", "Big streak", "#7"]);
});

it("anchors Goal-Gradient progress partly filled at start", async () => {
	const { computeGoalGradientPct } = await import("../src/client/components/goalGradient.ts");
	expect(computeGoalGradientPct(0, 22)).toBe(22);
	expect(computeGoalGradientPct(50, 22)).toBe(61);
	expect(computeGoalGradientPct(100, 22)).toBe(100);
});

it("enforces owner/operator/admin role resolution and blocks new admin proxy routes for anonymous users", async () => {
	const { resolveUserRole, isPrivilegedRole, canAccessAdminRoute } = await import("../src/index.ts");
	const roleTestEnv = {
		...env,
		OWNER_EMAILS: "owner@example.com",
		OWNER_FIREBASE_UID: "",
		OPERATOR_EMAILS: "operator@example.com",
	};
	expect(resolveUserRole("owner@example.com", "owner-uid-1", true, roleTestEnv as typeof env)).toBe("owner");
	expect(resolveUserRole("operator@example.com", "op-uid-1", true, roleTestEnv as typeof env)).toBe("operator");
	expect(resolveUserRole("random@example.com", "random-uid", true, roleTestEnv as typeof env)).toBe("viewer");
	expect(isPrivilegedRole("operator")).toBe(true);
	expect(isPrivilegedRole("viewer")).toBe(false);
	expect(canAccessAdminRoute("/api/admin/parameters", "POST", "operator")).toBe(false);
	expect(canAccessAdminRoute("/api/admin/parameters", "POST", "owner")).toBe(true);
	expect(canAccessAdminRoute("/api/admin/telegram/toggle", "POST", "operator")).toBe(true);

	for (const route of [
		"/api/admin/forecast",
		"/api/admin/feed",
		"/api/admin/research",
		"/api/admin/notifications",
		"/api/admin/telegram/status",
	]) {
		const r = await SELF.fetch(`https://example.com${route}`);
		expect(r.status).toBe(403);
	}
});

it("computes statistical research metrics, omissions, runs, and safe empty defaults", async () => {
	const { computeResearchAudit, computeDigitOmissions, computeSequenceRuns, filterBeadDraws } = await import(
		"../src/client/lib/statsEngine.ts"
	);
	expect(computeResearchAudit([]).total).toBe(0);
	expect(computeResearchAudit([]).shannonEntropyBits).toBe(0);

	const sample = [
		{ period: "1", number: 0, big_small: "Small", color: "red|violet" },
		{ period: "2", number: 5, big_small: "Big", color: "green|violet" },
		{ period: "3", number: 7, big_small: "Big", color: "green" },
	];
	expect(filterBeadDraws(sample, "violet").map((d) => d.number)).toEqual([0, 5]);
	const audit = computeResearchAudit(sample);
	expect(audit.total).toBe(3);
	expect(audit.bigCount).toBe(2);
	expect(audit.smallCount).toBe(1);
	const omissions = computeDigitOmissions(sample);
	expect(omissions.find((r) => r.digit === 7)?.currentOmission).toBe(0);
	expect(omissions.find((r) => r.digit === 0)?.currentOmission).toBe(2);
	const runs = computeSequenceRuns(sample);
	expect(runs.longestBigRun).toBe(2);
	expect(runs.currentStreak).toEqual({ label: "Big", length: 2 });
});

it("rejects oversized /internal/publish bodies and normalizes FastAPI live forecast fields", async () => {
	const { normalizeForecastSnapshot } = await import("../src/client/lib/forecastNormalizer.ts");
	const huge = "x".repeat(600 * 1024);
	const res = await SELF.fetch("https://example.com/internal/publish", {
		method: "POST",
		body: huge,
		headers: { "X-WinGo-Signature": "t=1,v1=" + "0".repeat(64) },
	});
	expect(res.status).toBe(413);

	const normalized = normalizeForecastSnapshot({
		forecast: {
			next_1: {
				period: "20261210100050101",
				predicted_digit: 7,
				predicted_size: "Big",
				predicted_color: "Green",
				predicted_size_prob: 0.64,
				kelly_staking: { recommended_stake_units: 2 },
			},
			predictions: [
				{
					horizon_label: "NEXT-1",
					period: "20261210100050101",
					predicted_digit: 7,
					predicted_size: "Big",
					predicted_color: "Green",
					predicted_size_prob: 0.64,
				},
			],
			sniper_optimization: {
				dual_leg_hedge: { strategy_headline: "Green (1.5u) + #7 (0.5u)" },
			},
		},
	});
	expect(normalized.horizons[0]?.sizeLabel).toBe("Big");
	expect(normalized.horizons[0]?.colorLabel).toBe("Green");
	expect(normalized.horizons[0]?.confidenceVal).toBe(0.64);
	expect(normalized.stakeDirective).toBe("2u");
	expect(normalized.hedgeHeadline).toBe("Green (1.5u) + #7 (0.5u)");

	const rustFallback = normalizeForecastSnapshot({
		horizon: [
			{
				step: 1,
				predicted_digit: 3,
				predicted_size: "Small",
				predicted_color: "Green",
				big_prob: 0.42,
				small_prob: 0.58,
			},
		],
		regime: {
			active_regime: "ALTERNATION",
			regime_probs: { momentum: 0.2, alternation: 0.6, diffusion: 0.2 },
		},
		hedging: {
			status: "HEDGED",
			total_hedged_outlay_inr: 150,
		},
		provenance: {
			source: "rust_cpu_fallback",
			engine: "rust_markov_hmm_fallback",
			cuda_available: false,
			degraded: true,
			degraded_reason: "ml_sidecar_unconfigured",
		},
	});
	expect(rustFallback.horizons[0]?.horizonLabel).toBe("NEXT-1");
	expect(rustFallback.horizons[0]?.confidenceVal).toBeCloseTo(0.58, 5);
	expect(rustFallback.regimeInfo?.regime).toBe("ALTERNATION");
	expect(rustFallback.regimeInfo?.p_alternation).toBe(0.6);
	expect(rustFallback.hedgeHeadline).toBe("HEDGED · Outlay ₹150");
	expect(rustFallback.provenance?.degraded).toBe(true);
	expect(rustFallback.provenance?.source).toBe("rust_cpu_fallback");
	expect(rustFallback.provenance?.degradedReason).toBe("ml_sidecar_unconfigured");
});

it("enforces Firebase JWT auth, viewer watchlist CRUD, operator 403 on admin POST, 400/502/409 error paths", async () => {
	const workerMod = await import("../src/index.ts");
	const worker = workerMod.default;
	const { publicKey, privateKey } = await generateKeyPair("RS256");
	const jwk = await exportJWK(publicKey);
	jwk.kid = "test-kid-1";
	jwk.use = "sig";
	jwk.alg = "RS256";

	const testEnv = {
		...env,
		FIREBASE_PROJECT_ID: "wingo-test-proj",
		SESSION_COOKIE_SECRET: "unit-test-cookie-secret-999999999",
		TURNSTILE_SECRET: "unit-test-turnstile-secret",
		TURNSTILE_HOSTNAMES: "example.com",
		OWNER_EMAILS: "owner@example.com",
		OPERATOR_EMAILS: "operator@example.com",
		OWNER_FIREBASE_UID: "",
		TEAM_DOMAIN: "",
		POLICY_AUD: "",
		ORIGIN_TUNNEL_URL: "https://origin.example.test",
		ORIGIN_TUNNEL_SECRET: "tun-sec",
		ORIGIN_ADMIN_TOKEN: "adm-tok",
	};

	const signFirebaseToken = async (uid: string, email: string) =>
		new SignJWT({ email, email_verified: true })
			.setProtectedHeader({ alg: "RS256", kid: "test-kid-1" })
			.setSubject(uid)
			.setIssuer("https://securetoken.google.com/wingo-test-proj")
			.setAudience("wingo-test-proj")
			.setIssuedAt()
			.setExpirationTime("5m")
			.sign(privateKey);

	let originShouldFail = false;
	const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async (input: RequestInfo | URL, init?: RequestInit) => {
		const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
		if (url.includes("googleapis.com/service_accounts")) {
			return new Response(JSON.stringify({ keys: [jwk] }), {
				status: 200,
				headers: { "Content-Type": "application/json" },
			});
		}
		if (url.includes("challenges.cloudflare.com/turnstile/v0/siteverify")) {
			const rawBody = typeof init?.body === "string" ? init.body : init?.body?.toString() ?? "";
			const tok = new URLSearchParams(rawBody).get("response") ?? "";
			const action = tok === "wl-ok" ? "watchlist" : "login";
			return new Response(JSON.stringify({ success: true, action, hostname: "example.com" }), {
				status: 200,
				headers: { "Content-Type": "application/json" },
			});
		}
		if (url.startsWith("https://origin.example.test/")) {
			if (originShouldFail) {
				throw new TypeError("fetch failed");
			}
			return new Response(JSON.stringify({ ok: true, upstream: url }), {
				status: 200,
				headers: { "Content-Type": "application/json" },
			});
		}
		throw new Error(`Unexpected external fetch in test: ${url}`);
	});

	try {
		const loginWith = async (uid: string, email: string) => {
			const idToken = await signFirebaseToken(uid, email);
			const res = await worker.fetch(
				new Request("https://example.com/api/auth/session", {
					method: "POST",
					headers: {
						Origin: "https://example.com",
						"Content-Type": "application/json",
						"CF-Connecting-IP": "203.0.113.10",
					},
					body: JSON.stringify({ idToken, turnstileToken: "login-ok" }),
				}),
				testEnv as typeof env,
			);
			expect(res.status).toBe(200);
			const setCookie = res.headers.get("Set-Cookie") ?? "";
			expect(setCookie).toContain("HttpOnly");
			return setCookie.split(";")[0] ?? "";
		};

		// 1. Viewer session -> watchlist CRUD + denied from admin GET
		const viewerCookie = await loginWith("uid-viewer-1", "viewer@example.com");
		const wlSave = await worker.fetch(
			new Request("https://example.com/api/watchlist", {
				method: "POST",
				headers: {
					Origin: "https://example.com",
					Cookie: viewerCookie,
					"Content-Type": "application/json",
				},
				body: JSON.stringify({ items: ["big", "7"], turnstileToken: "wl-ok" }),
			}),
			testEnv as typeof env,
		);
		expect(wlSave.status).toBe(200);
		const wlGet = await worker.fetch(
			new Request("https://example.com/api/watchlist", { headers: { Cookie: viewerCookie } }),
			testEnv as typeof env,
		);
		expect(wlGet.status).toBe(200);
		const wlJson = (await wlGet.json()) as { items?: string[] };
		expect(wlJson.items?.length).toBeGreaterThan(0);

		const wlDel = await worker.fetch(
			new Request("https://example.com/api/watchlist", {
				method: "DELETE",
				headers: { Origin: "https://example.com", Cookie: viewerCookie },
			}),
			testEnv as typeof env,
		);
		expect(wlDel.status).toBe(200);

		const viewerAdmin = await worker.fetch(
			new Request("https://example.com/api/admin/overview", { headers: { Cookie: viewerCookie } }),
			testEnv as typeof env,
		);
		expect(viewerAdmin.status).toBe(403);

		// 2. Operator session -> GET overview allowed, POST adminOnly parameters forbidden (403)
		const opCookie = await loginWith("uid-op-1", "operator@example.com");
		const opGet = await worker.fetch(
			new Request("https://example.com/api/admin/overview", { headers: { Cookie: opCookie } }),
			testEnv as typeof env,
		);
		expect(opGet.status).toBe(200);

		const opPostParam = await worker.fetch(
			new Request("https://example.com/api/admin/parameters", {
				method: "POST",
				headers: { Origin: "https://example.com", Cookie: opCookie, "Content-Type": "application/json" },
				body: JSON.stringify({ updates: { model_tier: "default" } }),
			}),
			testEnv as typeof env,
		);
		expect(opPostParam.status).toBe(403);

		// 3. Owner session -> POST parameters allowed, bad research window -> 400, unreachable origin -> 502
		const ownerCookie = await loginWith("uid-owner-1", "owner@example.com");
		const ownerPostParam = await worker.fetch(
			new Request("https://example.com/api/admin/parameters", {
				method: "POST",
				headers: { Origin: "https://example.com", Cookie: ownerCookie, "Content-Type": "application/json" },
				body: JSON.stringify({ updates: { model_tier: "default" } }),
			}),
			testEnv as typeof env,
		);
		expect(ownerPostParam.status).toBe(200);

		const badWin = await worker.fetch(
			new Request("https://example.com/api/admin/research?window=invalid", {
				headers: { Cookie: ownerCookie },
			}),
			testEnv as typeof env,
		);
		expect(badWin.status).toBe(400);

		originShouldFail = true;
		const downOrigin = await worker.fetch(
			new Request("https://example.com/api/admin/overview", { headers: { Cookie: ownerCookie } }),
			testEnv as typeof env,
		);
		expect(downOrigin.status).toBe(502);

		// 4. Stale /internal/publish timestamp -> 409
		const secret = env.EDGE_HMAC_SECRET || "dev-hmac-secret-replace-in-prod";
		const nowTs = Math.floor(Date.now() / 1000);
		const snapBody = JSON.stringify({ schema_version: 1, clock: { period: "1" }, recent_draws: [] });
		const freshSig = await signHmac(snapBody, secret, nowTs);
		const freshPub = await SELF.fetch("https://example.com/internal/publish", {
			method: "POST",
			body: snapBody,
			headers: { "X-WinGo-Signature": freshSig },
		});
		expect(freshPub.status).toBe(200);

		const staleSig = await signHmac(snapBody, secret, nowTs - 10);
		const stalePub = await SELF.fetch("https://example.com/internal/publish", {
			method: "POST",
			body: snapBody,
			headers: { "X-WinGo-Signature": staleSig },
		});
		expect(stalePub.status).toBe(409);
	} finally {
		fetchSpy.mockRestore();
	}
});
