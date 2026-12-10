import { bindings, defineConfig } from "cf/config";
import * as entrypoint from "./src/index.ts" with { type: "cf-worker" };

export default defineConfig({
	worker: {
		name: "wingo-web",
		compatibilityDate: "2026-12-05",
		entrypoint,
		assets: {
			htmlHandling: "auto-trailing-slash",
			notFoundHandling: "single-page-application",
			runWorkerFirst: [
				"/",
				"/admin*",
				"/watchlist*",
				"/api/*",
				"/internal/*",
				"/docs*",
				"/redoc*",
				"/openapi.json",
				"/metrics*",
				"/.env*",
				"/.git*",
			],
		},
		observability: {
			enabled: true,
			logs: { enabled: true },
			traces: { enabled: true },
		},
		env: {
			ASSETS: bindings.assets(),
			WINGO_PUBLIC_KV: bindings.kv({ id: "99ee7f17e3da4251aaf5cc49df460c3d" }),
			WINGO_USER_KV: bindings.kv({ id: "1ed8001e67004b4dace6ff91fc133554" }),
			PUBLIC_API_LIMITER: bindings.rateLimit({
				namespace: "1001",
				simple: { limit: 60, period: 10 },
			}),
			AUTH_ADMIN_LIMITER: bindings.rateLimit({
				namespace: "1002",
				simple: { limit: 10, period: 60 },
			}),
			OWNER_EMAILS: bindings.text(
				"raghvendrajaiswal1234@gmail.com,raghvendrajaiswal1429@gmail.com",
			),
			OPERATOR_EMAILS: bindings.text(""),
			EDGE_HMAC_SECRET: bindings.secret(),
			SESSION_COOKIE_SECRET: bindings.secret(),
			TURNSTILE_SECRET: bindings.secret(),
			TURNSTILE_HOSTNAMES: bindings.secret(),
			FIREBASE_PROJECT_ID: bindings.secret(),
			OWNER_FIREBASE_UID: bindings.secret(),
			TEAM_DOMAIN: bindings.secret(),
			POLICY_AUD: bindings.secret(),
			ORIGIN_TUNNEL_URL: bindings.secret(),
			ORIGIN_TUNNEL_SECRET: bindings.secret(),
			ORIGIN_ADMIN_TOKEN: bindings.secret(),
			ORIGIN_SERVICE_TOKEN_ID: bindings.secret(),
			ORIGIN_SERVICE_TOKEN_SECRET: bindings.secret(),
		},
	},
});
