# Product Brief — WinGo Edge Observatory

## What It Is

A read-only, edge-cached analytics web interface served on Cloudflare Workers. It publishes sanitized 30-second round summaries, settled draw history, empirical accuracy scorecards, and statistical randomness audits pushed via HMAC-signed snapshots from a private origin engine.

## Users & Access Boundaries

- **Anonymous visitors (Consumer):** View the live Next-1 summary, countdown ring, settled bead road, scorecard, and browser-side statistical research audits. Zero access to proprietary engine internals, GPU controls, Telegram dispatch, or admin APIs.
- **Signed-in viewers:** Everything above, plus personal Edge KV watchlists protected by Firebase Auth (lazy-loaded on demand) and Cloudflare Turnstile.
- **Owner / Operator / Admin:** Authenticated via verified session cookie (plus Cloudflare Access JWT when configured). Unlocks lazy-loaded operational decks (`AdminControlDecks.tsx` / `AdminConsole`) and origin archive research queries.

## Surface Modes

| Surface | Mode | Primary Goal |
| --- | --- | --- |
| Live AI Command Home (`LiveCommandHome.tsx`) | **Operate** | Instant 30s scanability, countdown clarity, calm chrome, zero clutter |
| Statistical Research (`StatisticalResearch.tsx`) | **Read / Operate** | Empirical test transparency, distributions, omissions, raw CSV/JSON export |
| Observatory Lab (`ObservatoryLab.tsx`, lazy chunk) | **Experience** | Interactive craft showcase housing WebGL2, 3D, procedural shaders, motion, and texture studies |
| Dimensional Spec Sheets (`/specs/*.html`) | **Read** | Unbranded monochrome architecture specifications, motion film, and isometric Hairline figure |

## Hard Engineering Constraints

1. **Zero slop on the primary cockpit:** The default Live AI Command Home stays quiet, fast, and restrained. Creative experiments live strictly inside the lazy-loaded **Observatory Lab** tab or standalone `/specs/` pages.
2. **Strict security posture:** CSP v3 nonces, SHA-384 Subresource Integrity (`sriIntegrityPlugin`) on built scripts/styles, zero external unpinned CDN scripts, and `npm audit --audit-level=high` returning `0 vulnerabilities`.
3. **Progressive disclosure:** Concise defaults always keep an explicit `"Show All Detailed Information"` toggle or `<details>` view for raw data and JSON snapshots.
4. **Reduced motion & fallbacks:** Every animated or WebGL2/3D module checks `prefers-reduced-motion`, pauses offscreen via `IntersectionObserver`, clamps DPR (`<= 2`), and provides a readable static fallback.

## Credits

- **Unslop methodology:** Created by Damir Sokolovsky ([@heydamir](https://x.com/heydamir)), licensed under CC BY 4.0.
