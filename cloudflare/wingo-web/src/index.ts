import { createRemoteJWKSet, jwtVerify } from "jose";

const FIREBASE_JWKS = createRemoteJWKSet(
	new URL("https://www.googleapis.com/service_accounts/v1/jwk/securetoken@system.gserviceaccount.com"),
);

const ACCESS_JWKS_CACHE = new Map<string, ReturnType<typeof createRemoteJWKSet>>();
const MAX_EDGE_BODY_BYTES = 512 * 1024;
const MAX_AUTH_BODY_BYTES = 32 * 1024;

function getAccessJwks(cleanTeam: string): ReturnType<typeof createRemoteJWKSet> {
	let cached = ACCESS_JWKS_CACHE.get(cleanTeam);
	if (!cached) {
		cached = createRemoteJWKSet(new URL(`${cleanTeam}/cdn-cgi/access/certs`));
		ACCESS_JWKS_CACHE.set(cleanTeam, cached);
	}
	return cached;
}

async function readBoundedBody(request: Request, maxBytes: number): Promise<{ text?: string; tooLarge?: boolean }> {
	const lenHdr = request.headers.get("Content-Length");
	if (lenHdr) {
		const declared = Number.parseInt(lenHdr, 10);
		if (Number.isFinite(declared) && declared > maxBytes) {
			return { tooLarge: true };
		}
	}
	if (!request.body) {
		return { text: "" };
	}
	const reader = request.body.getReader();
	const chunks: Uint8Array[] = [];
	let total = 0;
	try {
		while (true) {
			const { done, value } = await reader.read();
			if (done) break;
			if (!value) continue;
			total += value.byteLength;
			if (total > maxBytes) {
				await reader.cancel("payload_too_large").catch(() => {});
				return { tooLarge: true };
			}
			chunks.push(value);
		}
	} finally {
		reader.releaseLock();
	}
	const merged = new Uint8Array(total);
	let offset = 0;
	for (const chunk of chunks) {
		merged.set(chunk, offset);
		offset += chunk.byteLength;
	}
	return { text: textDecoder.decode(merged) };
}

const SENSITIVE_PATH_PREFIXES = [
	"/docs",
	"/redoc",
	"/openapi.json",
	"/metrics",
	"/.env",
	"/.git",
	"/api/v1",
	"/wp-login",
	"/wp-admin",
];

export type SessionRole = "owner" | "admin" | "operator" | "viewer";

interface SessionClaims {
	uid: string;
	email: string;
	role?: SessionRole;
	isAdmin: boolean;
	exp: number;
}

const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder();

function toB64Url(bytes: Uint8Array): string {
	let bin = "";
	for (const b of bytes) {
		bin += String.fromCharCode(b);
	}
	return btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/g, "");
}

function fromB64Url(segment: string): Uint8Array {
	const padded = segment.replace(/-/g, "+").replace(/_/g, "/");
	const padLen = (4 - (padded.length % 4)) % 4;
	const bin = atob(padded + "=".repeat(padLen));
	const out = new Uint8Array(bin.length);
	for (let i = 0; i < bin.length; i += 1) {
		out[i] = bin.charCodeAt(i);
	}
	return out;
}

function timingSafeBytesEqual(a: Uint8Array, b: Uint8Array): boolean {
	if (a.byteLength !== b.byteLength) {
		return false;
	}
	const subtleWithExt = crypto.subtle as SubtleCrypto & {
		timingSafeEqual?: (left: Uint8Array<ArrayBuffer>, right: Uint8Array<ArrayBuffer>) => boolean;
	};
	if (typeof subtleWithExt.timingSafeEqual === "function") {
		return subtleWithExt.timingSafeEqual(new Uint8Array(a), new Uint8Array(b));
	}
	let diff = 0;
	for (let i = 0; i < a.byteLength; i += 1) {
		diff |= (a[i] ?? 0) ^ (b[i] ?? 0);
	}
	return diff === 0;
}

async function importHmacKey(secret: string): Promise<CryptoKey> {
	return crypto.subtle.importKey(
		"raw",
		textEncoder.encode(secret),
		{ name: "HMAC", hash: "SHA-256" },
		false,
		["sign", "verify"],
	);
}

async function signSessionCookie(claims: SessionClaims, secret: string): Promise<string> {
	const payloadBytes = textEncoder.encode(JSON.stringify(claims));
	const payloadB64 = toB64Url(payloadBytes);
	const key = await importHmacKey(secret);
	const sig = new Uint8Array(
		await crypto.subtle.sign("HMAC", key, textEncoder.encode(payloadB64)),
	);
	return `${payloadB64}.${toB64Url(sig)}`;
}

async function verifySessionCookie(
	cookieHeader: string | null,
	secret: string,
	cookieName: string,
): Promise<SessionClaims | null> {
	if (!cookieHeader || !secret) {
		return null;
	}
	const rawPairs = cookieHeader.split(";");
	let token = "";
	for (const pair of rawPairs) {
		const idx = pair.indexOf("=");
		if (idx <= 0) continue;
		const k = pair.slice(0, idx).trim();
		if (k === cookieName) {
			token = pair.slice(idx + 1).trim();
			break;
		}
	}
	if (!token || !token.includes(".")) {
		return null;
	}
	const [payloadB64, sigB64] = token.split(".", 2);
	if (!payloadB64 || !sigB64) {
		return null;
	}
	try {
		const key = await importHmacKey(secret);
		const expectedSig = new Uint8Array(
			await crypto.subtle.sign("HMAC", key, textEncoder.encode(payloadB64)),
		);
		const actualSig = fromB64Url(sigB64);
		if (!timingSafeBytesEqual(expectedSig, actualSig)) {
			return null;
		}
		const parsed = JSON.parse(textDecoder.decode(fromB64Url(payloadB64))) as SessionClaims;
		if (!parsed || typeof parsed.uid !== "string" || typeof parsed.exp !== "number") {
			return null;
		}
		if (parsed.exp <= Math.floor(Date.now() / 1000)) {
			return null;
		}
		return parsed;
	} catch {
		return null;
	}
}

async function verifyTimestampedHmac(
	bodyText: string,
	signatureHeader: string | null,
	secret: string,
	maxSkewSeconds = 60,
): Promise<boolean> {
	if (!signatureHeader || !secret) {
		return false;
	}
	const parts: Record<string, string> = {};
	for (const item of signatureHeader.split(",")) {
		const eq = item.indexOf("=");
		if (eq > 0) {
			parts[item.slice(0, eq).trim()] = item.slice(eq + 1).trim();
		}
	}
	const tsStr = parts.t ?? "";
	const v1Hex = (parts.v1 ?? "").toLowerCase();
	if (!tsStr || !/^[0-9]+$/.test(tsStr) || !/^[0-9a-f]{64}$/.test(v1Hex)) {
		return false;
	}
	const tsNum = Number.parseInt(tsStr, 10);
	const nowSec = Math.floor(Date.now() / 1000);
	if (Math.abs(nowSec - tsNum) > maxSkewSeconds) {
		return false;
	}
	const key = await importHmacKey(secret);
	const expectedBuf = new Uint8Array(
		await crypto.subtle.sign("HMAC", key, textEncoder.encode(`${tsStr}.${bodyText}`)),
	);
	const actualBytes = new Uint8Array(32);
	for (let i = 0; i < 32; i += 1) {
		actualBytes[i] = Number.parseInt(v1Hex.slice(i * 2, i * 2 + 2), 16);
	}
	return timingSafeBytesEqual(expectedBuf, actualBytes);
}

async function verifyTurnstileToken(
	token: unknown,
	expectedAction: string,
	clientIp: string,
	env: Env,
): Promise<boolean> {
	const expectedHostnames = new Set(
		(env.TURNSTILE_HOSTNAMES ?? "")
			.split(",")
			.map((h) => h.trim().toLowerCase())
			.filter(Boolean),
	);
	if (
		!env.TURNSTILE_SECRET ||
		expectedHostnames.size === 0 ||
		typeof token !== "string" ||
		token.length === 0 ||
		token.length > 2048
	) {
		return false;
	}
	try {
		const r = await fetch("https://challenges.cloudflare.com/turnstile/v0/siteverify", {
			method: "POST",
			headers: { "Content-Type": "application/x-www-form-urlencoded" },
			signal: AbortSignal.timeout(10_000),
			body: new URLSearchParams({
				secret: env.TURNSTILE_SECRET,
				response: token,
				remoteip: clientIp,
			}),
		});
		if (!r.ok) {
			return false;
		}
		const result = (await r.json()) as {
			success?: boolean;
			action?: string;
			hostname?: string;
		};
		return Boolean(
			result.success === true &&
				result.action === expectedAction &&
				typeof result.hostname === "string" &&
				expectedHostnames.has(result.hostname.toLowerCase()),
		);
	} catch {
		return false;
	}
}

function getAllowedEmails(raw: string | undefined): Set<string> {
	return new Set(
		(raw ?? "")
			.split(",")
			.map((e) => e.trim().toLowerCase())
			.filter(Boolean),
	);
}

export function resolveUserRole(
	email: string,
	uid: string,
	emailVerified: boolean,
	env: Env,
): SessionRole {
	if (!emailVerified || !email || !uid) {
		return "viewer";
	}
	const cleanEmail = email.trim().toLowerCase();
	const ownerEmails = getAllowedEmails(env.OWNER_EMAILS);
	const operatorEmails = getAllowedEmails(env.OPERATOR_EMAILS);
	const pinnedUid = env.OWNER_FIREBASE_UID?.trim() || "";
	if (pinnedUid && uid === pinnedUid) {
		return "owner";
	}
	if (!pinnedUid && ownerEmails.has(cleanEmail)) {
		return "owner";
	}
	if (ownerEmails.has(cleanEmail)) {
		return "admin";
	}
	if (operatorEmails.has(cleanEmail)) {
		return "operator";
	}
	return "viewer";
}

export function isPrivilegedRole(role: SessionRole): boolean {
	return role === "owner" || role === "admin" || role === "operator";
}

const ALLOWED_RESEARCH_WINDOWS = new Set(["all", "1h", "6h", "12h", "24h", "7d", "30d"]);

const ADMIN_GET_MAP: Record<string, { upstreamPath: string; timeoutMs?: number }> = {
	"/api/admin/overview": { upstreamPath: "/api/v1/training/live/status", timeoutMs: 8_000 },
	"/api/admin/forecast": { upstreamPath: "/api/v1/forecast/live", timeoutMs: 12_000 },
	"/api/admin/feed": { upstreamPath: "/api/v1/feed?limit=100", timeoutMs: 8_000 },
	"/api/admin/notifications": { upstreamPath: "/api/v1/notifications?limit=25", timeoutMs: 8_000 },
	"/api/admin/parameters": { upstreamPath: "/api/v1/parameters", timeoutMs: 8_000 },
	"/api/admin/telegram/status": { upstreamPath: "/api/v1/telegram/status", timeoutMs: 8_000 },
};

export function canAccessAdminRoute(path: string, method: string, role: SessionRole): boolean {
	if (!isPrivilegedRole(role)) {
		return false;
	}
	if (method === "POST") {
		const spec = ADMIN_POST_MAP[path];
		if (spec?.adminOnly && role !== "owner" && role !== "admin") {
			return false;
		}
	}
	return true;
}

const ADMIN_POST_MAP: Record<string, { upstreamPath: string; timeoutMs?: number; adminOnly?: boolean }> = {
	"/api/admin/training/trigger": { upstreamPath: "/api/v1/training/live/trigger", timeoutMs: 15_000 },
	"/api/admin/training/start": { upstreamPath: "/api/v1/training/live/start", timeoutMs: 10_000 },
	"/api/admin/training/stop": { upstreamPath: "/api/v1/training/live/stop", timeoutMs: 10_000 },
	"/api/admin/ingestion/sync": { upstreamPath: "/api/v1/ingestion/sync-now", timeoutMs: 12_000 },
	"/api/admin/parameters": { upstreamPath: "/api/v1/parameters", timeoutMs: 8_000, adminOnly: true },
	"/api/admin/telegram/toggle": { upstreamPath: "/api/v1/telegram/toggle", timeoutMs: 8_000 },
	"/api/admin/telegram/mode": { upstreamPath: "/api/v1/telegram/mode", timeoutMs: 8_000 },
	"/api/admin/telegram/test": { upstreamPath: "/api/v1/telegram/test", timeoutMs: 10_000 },
};

function getAllowedOwnerEmails(env: Env): Set<string> {
	return getAllowedEmails(env.OWNER_EMAILS);
}

async function verifyCloudflareAccess(request: Request, env: Env): Promise<{ email: string } | null> {
	if (!env.TEAM_DOMAIN || !env.POLICY_AUD) {
		return null;
	}
	const token = request.headers.get("cf-access-jwt-assertion");
	if (!token) {
		return null;
	}
	try {
		const cleanTeam = env.TEAM_DOMAIN.trim().replace(/\/+$/, "");
		const jwks = getAccessJwks(cleanTeam);
		const { payload } = await jwtVerify(token, jwks, {
			issuer: cleanTeam,
			audience: env.POLICY_AUD,
		});
		const email = String(payload.email ?? "")
			.trim()
			.toLowerCase();
		const allowed = getAllowedOwnerEmails(env);
		if (!email || (allowed.size > 0 && !allowed.has(email))) {
			return null;
		}
		return { email };
	} catch {
		return null;
	}
}

function isSameOriginPost(request: Request): boolean {
	const origin = request.headers.get("Origin");
	if (!origin) {
		return false;
	}
	const reqOrigin = new URL(request.url).origin;
	return origin === reqOrigin;
}

export function normalizeWatchlistItems(rawInputs: unknown): string[] {
	const rawList = Array.isArray(rawInputs)
		? rawInputs
		: typeof rawInputs === "string"
			? [rawInputs]
			: [];
	const seenLower = new Set<string>();
	const cleaned: string[] = [];
	for (const entry of rawList) {
		const parts = String(entry).split(/[,;\n\r]+/);
		for (const part of parts) {
			const normalized = part.trim().replace(/\s+/g, " ");
			if (!normalized) continue;
			const key = normalized.toLowerCase();
			if (seenLower.has(key)) continue;
			seenLower.add(key);
			cleaned.push(normalized);
			if (cleaned.length >= 20) {
				return cleaned;
			}
		}
	}
	return cleaned;
}

export function serializeBootstrapJson(raw: string | null): string {
	if (!raw) {
		return "";
	}
	try {
		const parsed = JSON.parse(raw) as { schema_version?: number };
		if (typeof parsed !== "object" || parsed === null || parsed.schema_version !== 1) {
			return "";
		}
		return JSON.stringify(parsed)
			.replace(/</g, "\\u003c")
			.replace(/>/g, "\\u003e")
			.replace(/&/g, "\\u0026");
	} catch {
		return "";
	}
}

function resolveCorrelationId(request: Request): string {
	const incoming = request.headers.get("X-Correlation-ID")?.trim() ?? "";
	if (/^[A-Za-z0-9._-]{8,64}$/.test(incoming)) {
		return incoming;
	}
	return crypto.randomUUID();
}

function attachCorrelationHeader(response: Response, correlationId: string): Response {
	const headers = new Headers(response.headers);
	headers.set("X-Correlation-ID", correlationId);
	return new Response(response.body, {
		status: response.status,
		statusText: response.statusText,
		headers,
	});
}

async function proxyOriginJson(
	targetUrl: string,
	init: RequestInit,
	correlationId: string,
): Promise<Response> {
	try {
		const upstream = await fetch(targetUrl, init);
		const txt = await upstream.text();
		const respHeaders = {
			"Content-Type": "application/json; charset=utf-8",
			"Cache-Control": "no-store",
			"X-Content-Type-Options": "nosniff",
			"X-Frame-Options": "DENY",
			"Strict-Transport-Security": "max-age=31536000; includeSubDomains",
			"Referrer-Policy": "strict-origin-when-cross-origin",
			"Permissions-Policy": "camera=(), microphone=(), geolocation=()",
			"X-Correlation-ID": correlationId,
		};
		return new Response(txt, {
			status: upstream.status,
			headers: respHeaders,
		});
	} catch (err) {
		const isTimeout = err instanceof Error && (err.name === "TimeoutError" || err.name === "AbortError");
		return jsonResponse(
			{
				detail: isTimeout ? "Origin tunnel request timed out" : "Origin tunnel unreachable",
				correlationId,
			},
			isTimeout ? 504 : 502,
		);
	}
}

function jsonResponse(
	data: unknown,
	status = 200,
	extraHeaders: Record<string, string> = {},
): Response {
	return new Response(JSON.stringify(data), {
		status,
		headers: {
			"Content-Type": "application/json; charset=utf-8",
			"X-Content-Type-Options": "nosniff",
			"X-Frame-Options": "DENY",
			"Cache-Control": "no-store",
			"Referrer-Policy": "strict-origin-when-cross-origin",
			"Permissions-Policy": "camera=(), microphone=(), geolocation=()",
			"Strict-Transport-Security": "max-age=31536000; includeSubDomains; preload",
			...extraHeaders,
		},
	});
}

function applyHtmlSecurityHeaders(response: Response, nonce: string): Response {
	const headers = new Headers(response.headers);
	const csp = [
		"default-src 'self'",
		`script-src 'self' 'nonce-${nonce}' https://challenges.cloudflare.com https://apis.google.com`,
		"style-src 'self' 'unsafe-inline'",
		"img-src 'self' data:",
		"connect-src 'self' https://identitytoolkit.googleapis.com https://securetoken.googleapis.com https://challenges.cloudflare.com",
		"frame-src https://challenges.cloudflare.com https://*.firebaseapp.com",
		"object-src 'none'",
		"base-uri 'self'",
		"frame-ancestors 'none'",
		"form-action 'self'",
		"upgrade-insecure-requests",
	].join("; ");
	headers.set("Content-Security-Policy", csp);
	headers.set("X-Content-Type-Options", "nosniff");
	headers.set("X-Frame-Options", "DENY");
	headers.set("Referrer-Policy", "strict-origin-when-cross-origin");
	headers.set("Permissions-Policy", "camera=(), microphone=(), geolocation=()");
	headers.set("Strict-Transport-Security", "max-age=31536000; includeSubDomains; preload");
	headers.set("Cross-Origin-Opener-Policy", "same-origin-allow-popups");
	headers.set("Cache-Control", "no-store");
	return new Response(response.body, {
		status: response.status,
		statusText: response.statusText,
		headers,
	});
}

const SNAPSHOT_STALE_SECONDS = 45;

interface EdgeFreshness {
	snapshot_age_s: number | null;
	stale: boolean;
	stale_threshold_s: number;
	published_at_ms: number | null;
}

function computeSnapshotFreshness(
	rawValue: string | null,
	metadata: { publishedAtMs?: number } | null | undefined,
): EdgeFreshness {
	if (!rawValue) {
		return {
			snapshot_age_s: null,
			stale: true,
			stale_threshold_s: SNAPSHOT_STALE_SECONDS,
			published_at_ms: null,
		};
	}
	let publishedAtMs: number | null = null;
	let ageSeconds: number | null = null;
	if (metadata && typeof metadata.publishedAtMs === "number" && Number.isFinite(metadata.publishedAtMs)) {
		publishedAtMs = metadata.publishedAtMs;
		ageSeconds = Math.max(0, Math.round((Date.now() - metadata.publishedAtMs) / 1000));
	} else {
		try {
			const parsed = JSON.parse(rawValue) as { generated_at_ist?: string };
			if (typeof parsed.generated_at_ist === "string") {
				const iso = parsed.generated_at_ist.replace(" IST", "").trim().replace(" ", "T") + "+05:30";
				const parsedMs = Date.parse(iso);
				if (Number.isFinite(parsedMs)) {
					publishedAtMs = parsedMs;
					ageSeconds = Math.max(0, Math.round((Date.now() - parsedMs) / 1000));
				}
			}
		} catch {
			ageSeconds = null;
		}
	}
	const stale = ageSeconds === null || ageSeconds > SNAPSHOT_STALE_SECONDS;
	return {
		snapshot_age_s: ageSeconds,
		stale,
		stale_threshold_s: SNAPSHOT_STALE_SECONDS,
		published_at_ms: publishedAtMs,
	};
}

function enrichPublicSnapshotWithFreshness(rawValue: string, freshness: EdgeFreshness): string {
	try {
		const parsed = JSON.parse(rawValue) as Record<string, unknown>;
		if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
			parsed.edge_freshness = freshness;
			return JSON.stringify(parsed);
		}
	} catch {
		// pass through raw JSON if unparseable
	}
	return rawValue;
}

export default {
	async fetch(request: Request, env: Env): Promise<Response> {
		const correlationId = resolveCorrelationId(request);
		try {
			const res = await handleRequest(request, env, correlationId);
			return attachCorrelationHeader(res, correlationId);
		} catch {
			return attachCorrelationHeader(
				jsonResponse({ detail: "Edge gateway internal error", correlationId }, 500),
				correlationId,
			);
		}
	},
} satisfies ExportedHandler<Env>;

async function handleRequest(request: Request, env: Env, correlationId: string): Promise<Response> {
	const url = new URL(request.url);
	const path = url.pathname;
	const clientIp = request.headers.get("CF-Connecting-IP") || "127.0.0.1";
	const isHttps = url.protocol === "https:";
	const sessionCookieName = isHttps ? "__Host-wingo_session" : "wingo_session";

	// 1. Fail-closed edge block on scanner paths and direct backend API routes
	if (SENSITIVE_PATH_PREFIXES.some((prefix) => path === prefix || path.startsWith(`${prefix}/`))) {
		return jsonResponse({ detail: "Not found" }, 404);
	}

	// 1b. Lightweight Edge Health Probe (KV freshness only, zero origin touch)
	if (path === "/api/health") {
		if (request.method !== "GET") {
			return jsonResponse({ detail: "Method not allowed" }, 405);
		}
		const { value, metadata } = await env.WINGO_PUBLIC_KV.getWithMetadata<{
			publishedAtMs?: number;
		}>("latest");
		if (!value) {
			return jsonResponse({
				ok: true,
				status: "awaiting_snapshot",
				snapshot_age_s: null,
				stale: true,
				stale_threshold_s: SNAPSHOT_STALE_SECONDS,
				timezone: "IST (UTC+05:30)",
				correlationId,
			});
		}
		const freshness = computeSnapshotFreshness(value, metadata);
		return jsonResponse({
			ok: true,
			status: freshness.stale ? "degraded" : "ok",
			snapshot_age_s: freshness.snapshot_age_s,
			stale: freshness.stale,
			stale_threshold_s: freshness.stale_threshold_s,
			timezone: "IST (UTC+05:30)",
			correlationId,
		});
	}

	// 2. Signed snapshot ingestion webhook from private RTX Python origin
	if (path === "/internal/publish") {
		if (request.method !== "POST") {
			return jsonResponse({ detail: "Method not allowed" }, 405);
		}
		const bodyRes = await readBoundedBody(request, MAX_EDGE_BODY_BYTES);
		if (bodyRes.tooLarge) {
			return jsonResponse({ detail: "Payload too large" }, 413);
		}
		const rawBody = bodyRes.text ?? "";
		const sigHeader = request.headers.get("X-WinGo-Signature");
		const okSig = await verifyTimestampedHmac(
			rawBody,
			sigHeader,
			env.EDGE_HMAC_SECRET ?? "",
		);
		if (!okSig) {
			return jsonResponse({ detail: "Unauthorized publisher signature" }, 403);
		}
		const tsMatch = sigHeader ? /(?:^|,)\s*t=([0-9]+)/.exec(sigHeader) : null;
		const sigTsSec = tsMatch ? Number.parseInt(tsMatch[1] ?? "0", 10) : Math.floor(Date.now() / 1000);
		try {
			const parsed = JSON.parse(rawBody) as { schema_version?: number };
			if (typeof parsed !== "object" || parsed === null || parsed.schema_version !== 1) {
				return jsonResponse({ detail: "Invalid projection schema" }, 400);
			}
			const existing = await env.WINGO_PUBLIC_KV.getWithMetadata<{ publishedTsSec?: number }>("latest");
			if (
				existing.metadata &&
				typeof existing.metadata.publishedTsSec === "number" &&
				sigTsSec < existing.metadata.publishedTsSec
			) {
				return jsonResponse({ detail: "Stale out-of-order snapshot rejected" }, 409);
			}
			await env.WINGO_PUBLIC_KV.put("latest", rawBody, {
				metadata: { publishedAtMs: Date.now(), publishedTsSec: sigTsSec },
			});
			return jsonResponse({ published: true }, 200);
		} catch {
			return jsonResponse({ detail: "Malformed JSON" }, 400);
		}
	}

	// 3. Public Read-Only Signal Showcase (Anonymous Option 1B — Edge KV only, zero origin touch)
	if (path === "/api/public/live") {
		if (request.method !== "GET") {
			return jsonResponse({ detail: "Method not allowed" }, 405);
		}
		const { success } = await env.PUBLIC_API_LIMITER.limit({ key: `pub:${clientIp}` });
		if (!success) {
			return jsonResponse({ detail: "Rate limit exceeded" }, 429, { "Retry-After": "10" });
		}
		const { value: cached, metadata } = await env.WINGO_PUBLIC_KV.getWithMetadata<{
			publishedAtMs?: number;
		}>("latest");
		const freshness = computeSnapshotFreshness(cached, metadata);
		if (!cached) {
			return jsonResponse(
				{
					schema_version: 1,
					status: "awaiting_snapshot",
					timezone: "IST (UTC+05:30)",
					clock: { period: "", countdown_s: 0, phase: "OPEN", server_time_ist: "" },
					recent_draws: [],
					next_1_summary: null,
					scorecard: {
						total_audited: 0,
						size_accuracy_pct: 50.0,
						color_accuracy_pct: 40.0,
						top3_accuracy_pct: 30.0,
						recent_chips: [],
					},
					edge_freshness: freshness,
				},
				200,
				{
					"Cache-Control": "public, max-age=2, stale-while-revalidate=5",
					"X-WinGo-Snapshot-Stale": "true",
				},
			);
		}
		const enriched = enrichPublicSnapshotWithFreshness(cached, freshness);
		return new Response(enriched, {
			status: 200,
			headers: {
				"Content-Type": "application/json; charset=utf-8",
				"Cache-Control": "public, max-age=2, stale-while-revalidate=5",
				"X-WinGo-Snapshot-Age-S": freshness.snapshot_age_s !== null ? String(freshness.snapshot_age_s) : "",
				"X-WinGo-Snapshot-Stale": freshness.stale ? "true" : "false",
				"X-Content-Type-Options": "nosniff",
				"X-Frame-Options": "DENY",
				"Strict-Transport-Security": "max-age=31536000; includeSubDomains",
				"Referrer-Policy": "strict-origin-when-cross-origin",
				"Permissions-Policy": "camera=(), microphone=(), geolocation=()",
			},
		});
	}

		// 4. Auth Session Endpoints (Firebase JWT + Turnstile CAPTCHA -> Signed HttpOnly Cookie)
		if (path.startsWith("/api/auth/")) {
			const isAuthRead = path === "/api/auth/me" && request.method === "GET";
			const limiterBinding = isAuthRead ? env.PUBLIC_API_LIMITER : env.AUTH_ADMIN_LIMITER;
			const { success } = await limiterBinding.limit({ key: `auth:${isAuthRead ? "r" : "w"}:${clientIp}` });
			if (!success) {
				return jsonResponse({ detail: "Rate limit exceeded" }, 429, { "Retry-After": isAuthRead ? "10" : "60" });
			}

			if (path === "/api/auth/session" && request.method === "POST") {
				if (!isSameOriginPost(request)) {
					return jsonResponse({ detail: "Invalid CSRF Origin" }, 403);
				}
				if (!env.FIREBASE_PROJECT_ID || !env.SESSION_COOKIE_SECRET) {
					return jsonResponse({ detail: "Authentication service not configured" }, 503);
				}
				const authBodyRes = await readBoundedBody(request, MAX_AUTH_BODY_BYTES);
				if (authBodyRes.tooLarge) {
					return jsonResponse({ detail: "Payload too large" }, 413);
				}
				let body: { idToken?: string; turnstileToken?: string };
				try {
					body = JSON.parse(authBodyRes.text ?? "") as { idToken?: string; turnstileToken?: string };
				} catch {
					return jsonResponse({ detail: "Malformed JSON" }, 400);
				}
				const turnstileOk = await verifyTurnstileToken(
					body.turnstileToken,
					"login",
					clientIp,
					env,
				);
				if (!turnstileOk) {
					return jsonResponse({ detail: "Turnstile verification failed" }, 403);
				}
				if (!body.idToken || typeof body.idToken !== "string") {
					return jsonResponse({ detail: "Missing Firebase ID token" }, 400);
				}
				try {
					const issuer = `https://securetoken.google.com/${env.FIREBASE_PROJECT_ID}`;
					const { payload } = await jwtVerify(body.idToken, FIREBASE_JWKS, {
						issuer,
						audience: env.FIREBASE_PROJECT_ID,
					});
					const uid = String(payload.sub ?? "").trim();
					const email = String(payload.email ?? "")
						.trim()
						.toLowerCase();
					const emailVerified = Boolean(payload.email_verified);
					if (!uid || !email || !emailVerified) {
						return jsonResponse({ detail: "Verified email account required" }, 403);
					}
					const role = resolveUserRole(email, uid, emailVerified, env);
					const isAdmin = isPrivilegedRole(role);
					const exp = Math.floor(Date.now() / 1000) + 3600;
					const signed = await signSessionCookie(
						{ uid, email, role, isAdmin, exp },
						env.SESSION_COOKIE_SECRET,
					);
					const secureAttr = isHttps ? "; Secure" : "";
					return jsonResponse(
						{ authenticated: true, email, role, isAdmin, isPrivileged: isAdmin },
						200,
						{
							"Set-Cookie": `${sessionCookieName}=${signed}; HttpOnly${secureAttr}; SameSite=Lax; Path=/; Max-Age=3600`,
							Vary: "Cookie",
						},
					);
				} catch {
					return jsonResponse({ detail: "Invalid Firebase ID token" }, 401);
				}
			}

			if (path === "/api/auth/logout" && request.method === "POST") {
				if (!isSameOriginPost(request)) {
					return jsonResponse({ detail: "Invalid CSRF Origin" }, 403);
				}
				const secureAttr = isHttps ? "; Secure" : "";
				return jsonResponse(
					{ authenticated: false },
					200,
					{
						"Set-Cookie": `${sessionCookieName}=; HttpOnly${secureAttr}; SameSite=Lax; Path=/; Max-Age=0`,
						Vary: "Cookie",
					},
				);
			}

			if (path === "/api/auth/me" && request.method === "GET") {
				const session = await verifySessionCookie(
					request.headers.get("Cookie"),
					env.SESSION_COOKIE_SECRET ?? "",
					sessionCookieName,
				);
				if (!session) {
					return jsonResponse(
						{ authenticated: false, role: "viewer", isAdmin: false, isPrivileged: false },
						200,
						{ Vary: "Cookie" },
					);
				}
				const role: SessionRole = session.role ?? (session.isAdmin ? "owner" : "viewer");
				const isPrivileged = Boolean(session.isAdmin || isPrivilegedRole(role));
				return jsonResponse(
					{ authenticated: true, email: session.email, role, isAdmin: isPrivileged, isPrivileged },
					200,
					{ Vary: "Cookie" },
				);
			}

			return jsonResponse({ detail: "Not found" }, 404);
		}

		// 5. Optional Signed-In Consumer Watchlist (Isolated in WINGO_USER_KV, zero origin access)
		if (path === "/api/watchlist") {
			const session = await verifySessionCookie(
				request.headers.get("Cookie"),
				env.SESSION_COOKIE_SECRET ?? "",
				sessionCookieName,
			);
			if (!session) {
				return jsonResponse({ detail: "Authentication required" }, 401, { Vary: "Cookie" });
			}
			const kvKey = `watchlist:${session.uid}`;
			if (request.method === "GET") {
				const raw = await env.WINGO_USER_KV.get(kvKey);
				if (!raw) {
					return jsonResponse({ items: [] }, 200, { Vary: "Cookie" });
				}
				try {
					return jsonResponse(JSON.parse(raw), 200, { Vary: "Cookie" });
				} catch {
					return jsonResponse({ items: [] }, 200, { Vary: "Cookie" });
				}
			}
			if (request.method === "DELETE") {
				if (!isSameOriginPost(request)) {
					return jsonResponse({ detail: "Invalid CSRF Origin" }, 403);
				}
				const { success } = await env.AUTH_ADMIN_LIMITER.limit({ key: `wl:${clientIp}` });
				if (!success) {
					return jsonResponse({ detail: "Rate limit exceeded" }, 429, { "Retry-After": "60" });
				}
				await env.WINGO_USER_KV.delete(kvKey);
				return jsonResponse({ deleted: true, items: [] }, 200, { Vary: "Cookie" });
			}
			if (request.method === "POST") {
				if (!isSameOriginPost(request)) {
					return jsonResponse({ detail: "Invalid CSRF Origin" }, 403);
				}
				const { success } = await env.AUTH_ADMIN_LIMITER.limit({ key: `wl:${clientIp}` });
				if (!success) {
					return jsonResponse({ detail: "Rate limit exceeded" }, 429, { "Retry-After": "60" });
				}
				const wlBodyRes = await readBoundedBody(request, MAX_AUTH_BODY_BYTES);
				if (wlBodyRes.tooLarge) {
					return jsonResponse({ detail: "Payload too large" }, 413);
				}
				let body: { items?: string[]; rawInput?: string; turnstileToken?: string };
				try {
					body = JSON.parse(wlBodyRes.text ?? "") as { items?: string[]; rawInput?: string; turnstileToken?: string };
				} catch {
					return jsonResponse({ detail: "Malformed JSON" }, 400);
				}
				const turnstileOk = await verifyTurnstileToken(
					body.turnstileToken,
					"watchlist",
					clientIp,
					env,
				);
				if (!turnstileOk) {
					return jsonResponse({ detail: "Turnstile verification failed" }, 403);
				}
				const items = normalizeWatchlistItems(body.items ?? []);
				const rawInput =
					typeof body.rawInput === "string" && body.rawInput.trim().length > 0
						? body.rawInput.slice(0, 2000)
						: undefined;
				const saved = { items, ...(rawInput ? { rawInput } : {}), updatedAt: new Date().toISOString() };
				await env.WINGO_USER_KV.put(kvKey, JSON.stringify(saved));
				return jsonResponse(saved, 200, { Vary: "Cookie" });
			}
			return jsonResponse({ detail: "Method not allowed" }, 405);
		}

		// 6. Owner-Only Double-Locked Admin Gateway (/api/admin/* -> Private Cloudflare Tunnel)
		if (path.startsWith("/api/admin/")) {
			const isAdminRead = request.method === "GET";
			const adminLimiter = isAdminRead ? env.PUBLIC_API_LIMITER : env.AUTH_ADMIN_LIMITER;
			const { success } = await adminLimiter.limit({ key: `adm:${isAdminRead ? "r" : "w"}:${clientIp}` });
			if (!success) {
				return jsonResponse({ detail: "Rate limit exceeded" }, 429, { "Retry-After": isAdminRead ? "10" : "60" });
			}
			const accessRequired = Boolean(env.TEAM_DOMAIN && env.POLICY_AUD);
			const accessUser = accessRequired ? await verifyCloudflareAccess(request, env) : { email: "firebase-owner-fallback" };
			const session = await verifySessionCookie(
				request.headers.get("Cookie"),
				env.SESSION_COOKIE_SECRET ?? "",
				sessionCookieName,
			);
			const sessionRole: SessionRole = session?.role ?? (session?.isAdmin ? "owner" : "viewer");
			if (!accessUser || !session || !isPrivilegedRole(sessionRole)) {
				return jsonResponse({ detail: "Owner/Operator/Admin verification required" }, 403);
			}
			if (!env.ORIGIN_TUNNEL_URL || !env.ORIGIN_ADMIN_TOKEN || !env.ORIGIN_TUNNEL_SECRET) {
				return jsonResponse(
					{
						detail:
							"Privileged session verified! Connect your local cloudflared tunnel (ORIGIN_TUNNEL_URL) to unlock live GPU, Research, and Telegram controls.",
					},
					503,
				);
			}

			const originBase = env.ORIGIN_TUNNEL_URL.replace(/\/+$/, "");
			const originHeaders: Record<string, string> = {
				Authorization: `Bearer ${env.ORIGIN_ADMIN_TOKEN}`,
				"X-WinGo-Tunnel-Secret": env.ORIGIN_TUNNEL_SECRET,
				"CF-Connecting-IP": clientIp,
				"X-Correlation-ID": correlationId,
			};
			if (env.ORIGIN_SERVICE_TOKEN_ID && env.ORIGIN_SERVICE_TOKEN_SECRET) {
				originHeaders["CF-Access-Client-Id"] = env.ORIGIN_SERVICE_TOKEN_ID;
				originHeaders["CF-Access-Client-Secret"] = env.ORIGIN_SERVICE_TOKEN_SECRET;
			}

			if (path === "/api/admin/research" && request.method === "GET") {
				const win = (url.searchParams.get("window") || "all").trim().toLowerCase();
				if (!ALLOWED_RESEARCH_WINDOWS.has(win)) {
					return jsonResponse({ detail: "Invalid research time window" }, 400);
				}
				return proxyOriginJson(
					`${originBase}/api/v1/analysis/statistical?window=${encodeURIComponent(win)}`,
					{ headers: originHeaders, signal: AbortSignal.timeout(12_000) },
					correlationId,
				);
			}

			if (request.method === "GET") {
				const routeSpec = ADMIN_GET_MAP[path];
				if (routeSpec) {
					return proxyOriginJson(
						`${originBase}${routeSpec.upstreamPath}`,
						{ headers: originHeaders, signal: AbortSignal.timeout(routeSpec.timeoutMs ?? 8_000) },
						correlationId,
					);
				}
			}

			if (request.method === "POST") {
				if (!isSameOriginPost(request)) {
					return jsonResponse({ detail: "Invalid CSRF Origin" }, 403);
				}
				if (path === "/api/admin/notifications/ack") {
					const ackBodyRes = await readBoundedBody(request, MAX_AUTH_BODY_BYTES);
					if (ackBodyRes.tooLarge) {
						return jsonResponse({ detail: "Payload too large" }, 413);
					}
					let ackBody: { alert_id?: string };
					try {
						ackBody = JSON.parse(ackBodyRes.text ?? "") as { alert_id?: string };
					} catch {
						return jsonResponse({ detail: "Malformed JSON" }, 400);
					}
					const alertId = String(ackBody.alert_id ?? "").trim();
					if (!/^[A-Za-z0-9._-]{1,64}$/.test(alertId)) {
						return jsonResponse({ detail: "Invalid alert_id" }, 400);
					}
					return proxyOriginJson(
						`${originBase}/api/v1/notifications/${encodeURIComponent(alertId)}/ack`,
						{
							method: "POST",
							headers: { ...originHeaders, "Content-Type": "application/json" },
							body: JSON.stringify({ actor: session.email }),
							signal: AbortSignal.timeout(8_000),
						},
						correlationId,
					);
				}
				const postSpec = ADMIN_POST_MAP[path];
				if (postSpec) {
					if (!canAccessAdminRoute(path, request.method, sessionRole)) {
						return jsonResponse({ detail: "Owner/Admin role required for parameter changes" }, 403);
					}
					const postBodyRes = await readBoundedBody(request, MAX_AUTH_BODY_BYTES);
					if (postBodyRes.tooLarge) {
						return jsonResponse({ detail: "Payload too large" }, 413);
					}
					const rawBody = postBodyRes.text ?? "";
					return proxyOriginJson(
						`${originBase}${postSpec.upstreamPath}`,
						{
							method: "POST",
							headers: { ...originHeaders, "Content-Type": "application/json" },
							body: rawBody || "{}",
							signal: AbortSignal.timeout(postSpec.timeoutMs ?? 12_000),
						},
						correlationId,
					);
				}
			}

			return jsonResponse({ detail: "Unknown admin route" }, 404);
		}

		// 7. Unknown /api/* fails closed at the edge
		if (path.startsWith("/api/")) {
			return jsonResponse({ detail: "Not found" }, 404);
		}

		// 8. Protect /admin route before even returning Admin chunk if CF Access fails (when configured)
		if (path === "/admin" || path.startsWith("/admin/")) {
			if (env.TEAM_DOMAIN && env.POLICY_AUD) {
				const accessUser = await verifyCloudflareAccess(request, env);
				if (!accessUser) {
					return jsonResponse({ detail: "Cloudflare Access required" }, 403);
				}
			}
		}

		// 9. Static Assets SPA response with strict CSP v3 nonce + 0ms inline KV bootstrap
		const nonce = crypto.randomUUID();
		const assetFetcher = (env as { ASSETS?: Fetcher }).ASSETS;
		const [assetRes, kvEntry] = await Promise.all([
			assetFetcher
				? assetFetcher.fetch(request)
				: Promise.resolve(
						new Response(
							'<!doctype html><html><head><title>WinGo</title></head><body><div id="root"></div><script type="module" src="/assets/app.js"></script></body></html>',
							{ status: 200, headers: { "Content-Type": "text/html; charset=utf-8" } },
						),
					),
			env.WINGO_PUBLIC_KV.getWithMetadata<{ publishedAtMs?: number }>("latest"),
		]);
		const ctype = assetRes.headers.get("Content-Type") || "";
		if (ctype.includes("text/html")) {
			const html = await assetRes.text();
			const injectBootstrap = !path.startsWith("/specs/");
			const enrichedBootstrap =
				injectBootstrap && kvEntry.value
					? enrichPublicSnapshotWithFreshness(
							kvEntry.value,
							computeSnapshotFreshness(kvEntry.value, kvEntry.metadata),
						)
					: null;
			const bootstrapJson = serializeBootstrapJson(enrichedBootstrap);
			const bootstrapTag = bootstrapJson
				? `<script id="wingo-bootstrap" type="application/json" nonce="${nonce}">${bootstrapJson}</script>`
				: "";
			const withBootstrap = bootstrapTag
				? html.includes("</body>")
					? html.replace("</body>", () => `${bootstrapTag}</body>`)
					: `${html}${bootstrapTag}`
				: html;
			const noncedHtml = withBootstrap.replace(/<script\b(?![^>]*\bnonce=)/gi, `<script nonce="${nonce}"`);
			return applyHtmlSecurityHeaders(
				new Response(noncedHtml, { status: assetRes.status, headers: assetRes.headers }),
				nonce,
			);
		}
		return assetRes;
}
