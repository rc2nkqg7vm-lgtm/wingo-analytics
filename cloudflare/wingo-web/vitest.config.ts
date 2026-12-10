import { cloudflareTest } from "@cloudflare/vitest-plugin";
import { defineConfig } from "vite-plus";

export default defineConfig({
	plugins: [
		cloudflareTest({
			config: true,
			miniflare: {
				bindings: {
					EDGE_HMAC_SECRET: "test-hmac-secret-123",
					SESSION_COOKIE_SECRET: "test-cookie-secret-123",
				},
			},
		}),
	],
});
