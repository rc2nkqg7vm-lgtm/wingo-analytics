import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { cloudflare } from "@cloudflare/vite-plugin";
import react from "@vitejs/plugin-react";
import type { Plugin } from "vite-plus";
import { defineConfig } from "vite-plus";

/** Injects deterministic SHA-384 Subresource Integrity hashes onto built local HTML script/link tags. */
function sriIntegrityPlugin(): Plugin {
	return {
		name: "wingo-sri-integrity",
		enforce: "post",
		apply: "build",
		writeBundle(outputOptions) {
			const rootDir = outputOptions.dir
				? path.resolve(outputOptions.dir)
				: path.resolve(import.meta.dirname, ".cloudflare/output/v1/workers/default/assets");
			const htmlPath = path.join(rootDir, "index.html");
			if (!fs.existsSync(htmlPath)) {
				return;
			}
			let html = fs.readFileSync(htmlPath, "utf8");
			const computeSri = (relHref: string): string | null => {
				const cleanRel = relHref.replace(/^\//, "");
				const target = path.join(rootDir, cleanRel);
				if (!fs.existsSync(target) || fs.statSync(target).isDirectory()) {
					return null;
				}
				const hash = createHash("sha384").update(fs.readFileSync(target)).digest("base64");
				return `sha384-${hash}`;
			};
			html = html.replace(
				/<script\b([^>]*\bsrc="([^"]+)"[^>]*)>/gi,
				(full, attrs: string, src: string) => {
					if (/integrity=/i.test(attrs) || /^https?:\/\//i.test(src)) {
						return full;
					}
					const sri = computeSri(src);
					if (!sri) return full;
					const hasCors = /crossorigin/i.test(attrs);
					return `<script${attrs} integrity="${sri}"${hasCors ? "" : ' crossorigin="anonymous"'}>`;
				},
			);
			html = html.replace(
				/<link\b([^>]*\brel="stylesheet"[^>]*\bhref="([^"]+)"[^>]*)>/gi,
				(full, attrs: string, href: string) => {
					if (/integrity=/i.test(attrs) || /^https?:\/\//i.test(href)) {
						return full;
					}
					const sri = computeSri(href);
					if (!sri) return full;
					const hasCors = /crossorigin/i.test(attrs);
					return `<link${attrs} integrity="${sri}"${hasCors ? "" : ' crossorigin="anonymous"'}>`;
				},
			);
			fs.writeFileSync(htmlPath, html, "utf8");
		},
	};
}

export default defineConfig({
	plugins: [cloudflare(), react(), sriIntegrityPlugin()],
	fmt: { useTabs: true },
	lint: {
		options: { typeAware: true, typeCheck: true },
	},
});
