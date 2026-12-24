# Design System — WinGo Edge Observatory

## Direction (Unslop 5-Line Spec)

- **Product:** A 30-second live signal observatory and empirical randomness ledger served from Cloudflare Edge for anonymous observers and authenticated operators.
- **Character:** Quiet, instrumented, exact.
- **World:** Technical instruments, monochrome drafting paper, and calibrated night-shift displays.
- **Moments:** The 30-second Countdown Ring paired with the color-coded settled Bead Road (and inside the lazy-loaded **Observatory Lab**, interactive procedural worlds and shaders).
- **Signature:** Crisp `tabular-nums` alignment with a single live status indicator dot and monochrome hairline borders.

> Credit: Unslop design pass adapted from Damir Sokolovsky (`heydamir/unslop`, CC BY 4.0).

## Tokens

### Spacing (4px Grid)

`4px · 8px · 12px · 16px · 20px · 24px · 32px · 40px · 48px`

- Inside controls: `8px 12px` / `8px 16px`
- Related items / chip rows: `8px`
- Card padding: `20px` (mobile `16px`)
- Section gaps: `20px` / `24px`
- Shell max width: `1200px` (fluid on mobile)

### Neutral Ramp (Light Ink / Graphite)

| Role | Token | Value |
| --- | --- | --- |
| Page background | `--wg-bg` | `#f5f7fa` |
| Primary surface / card | `--wg-surface` | `#ffffff` |
| Raised surface (inputs, inactive tracks) | `--wg-raised` | `#eceff4` |
| Hairline border | `--wg-border` | `rgba(17, 24, 39, 0.08)` |
| Strong border | `--wg-border-strong` | `rgba(17, 24, 39, 0.14)` |
| Primary text | `--wg-text` | `#111827` |
| Secondary text | `--wg-text-secondary` | `#4b5565` |
| Muted text | `--wg-text-muted` | `#64748b` |
| Single chrome accent | `--wg-accent` | `#0071e3` (hover `#0066cc`) |

Semantic colors are muted and reserved strictly for meaning: positive `#059669` / `#065f46`, warning `#b45309` / `#92400e`, danger `#dc2626` / `#991b1b`. Zero hue-to-hue background gradients, zero colored glows, zero uppercase tracked label spam.

### Typography

- **Interface:** `-apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", Roboto, sans-serif`
- **Monospace (figures, period codes, raw JSON, ASCII):** `ui-monospace, "SF Mono", "JetBrains Mono", Consolas, monospace`
- **Weights:** `400` (body), `500` (labels/nav/metrics), `600` (rare emphasis — no `700–900` headings)
- **Case:** Sentence case everywhere; `tabular-nums` on every numeric readout.

### Radius (Nested: `inner = outer - pad >= 4`)

- Small badge / keycap / digit pill: `6px`
- Button / input / row: `8px`
- Card: `16px` (inner sub-elements at `8px–12px`)
- Panel / sticky header: `16px`

### Motion

- `--wg-spring`: `cubic-bezier(0.22, 1, 0.36, 1)` upgraded via `@supports (transition-timing-function: linear(0, 1))`
- Global `@media (prefers-reduced-motion: reduce)` collapses transforms and animations cleanly.

## 21-Skill Integration Matrix (Honest Status)

| Category | Skill | Where It Lives | Implementation Status |
| --- | --- | --- | --- |
| **Taste** | `unslop` | `src/client/styles.css`, `App.tsx`, `LiveCommandHome.tsx` | **Applied** — 4px grid, ink neutral ramp, single accent, sentence case, `400/500/600` weights, quiet chrome, nested radii |
| **Taste** | `impeccable` | `PRODUCT.md`, `DESIGN.md`, all UI surfaces | **Applied** — Surface modes (`Operate`, `Read`, `Experience`), contrast/focus/reduced-motion discipline |
| **Taste** | `dimensional-drawing` | `public/specs/card-architecture.html` | **Applied** — Standalone unbranded monochrome SVG spec sheet with variable codes, formulas, shadow envelope, exploded stack |
| **Taste** | `dimensional-drawing-motion` | `public/specs/card-motion.html` | **Applied** — Standalone ~11s pure-`render(t)` monochrome motion film with play/pause/scrub |
| **UI** | `shadcn` | `src/client/components/ui/Primitives.tsx` | **Adapted (no Tailwind v4)** — `data-slot` semantic primitives (`Card`, `Badge`, `Alert`, `Separator`, `TabsList`/`TabsTrigger`); CLI registry requires Tailwind v4 |
| **UI** | `liquid-glass` | Documented only (see below) | **Opt-in / Not Installed** — Hard Rule #1/#4 forbids re-implementing its WebGL2 shader and requires React 19 + Tailwind v4 + `@ui-sdk/*` beta via `npx shadcn@4.24.1` |
| **UI** | `looseleaf` | `src/client/components/lab/LooseleafNoteCard.tsx` | **Adapted (`--ll-*` CSS tokens + seeded SVG ink border)** — Official `@looseleaf` registry requires Tailwind v4 + Radix shadcn setup |
| **UI** | `canvas-ui` | `src/client/components/lab/CanvasFluidStage.tsx` | **Applied (lazy chunk)** — Standalone WebGL2 shader distortion stage with selectable live DOM overlay + static fallback |
| **Motion** | `hairline-create` | `public/specs/hairline-signal.html` | **Applied** — Standalone monochrome isometric rounded-solid figure answering the pointer with damped springs + 4-stop tour |
| **Motion** | `hairline-adopt` | `public/specs/hairline-signal.html` | **Applied** — Rebuilds the WinGo 30s round ring mark as concentric isometric solids (no SVG tracing) |
| **Motion** | `ascii-rest` | `src/client/components/lab/AsciiTelemetryPanel.tsx` | **Installed & Applied (`ascii.rest@0.4.0`, lazy)** — Real `<Ascii>` & `<Banner>` components with `line-height: 1.2; margin: 0` |
| **Motion** | `gsap` | `src/client/components/lab/GsapChoreographyDeck.tsx` | **Installed & Applied (`gsap@3.15.1`, lazy)** — `gsap.matchMedia()` reduced-motion-safe staggered GPU timeline |
| **Motion** | `tegaki` | `src/client/components/lab/TegakiSignature.tsx` | **Installed & Applied (`tegaki@1.1.0`, lazy)** — Focal handwritten SVG reveal (`"Live Observatory"`) with static reduced-motion fallback |
| **Texture** | `css-doodle` | `src/client/components/lab/TextureStudiesPanel.tsx` | **Installed & Applied (`css-doodle@0.77.0`, lazy)** — Bounded `@grid: 8`, `aria-hidden="true"` procedural CSS tile art |
| **Texture** | `spectral-js` | `src/client/lib/spectralRamp.ts` + Lab comparison | **Installed & Applied (`spectral.js@3.0.0`, lazy)** — True Kubelka-Munk pigment mixing vs naive RGB ramp |
| **Texture** | `glsl-studies` | `src/client/components/lab/GlslStudyCanvas.tsx` | **Applied (lazy chunk)** — WebGL2 `#version 300 es` procedural fragment shader following `uResolution` / `uTime` mod 3 / `uLoop` contract |
| **Texture** | `maptoposter` | `src/client/components/lab/MapPosterWorkflow.tsx` | **Documented CLI workflow** — Python OSM poster generator (`originalankur/maptoposter`); shows curated themes + copyable `uv run` command (no faked OSM data) |
| **Worlds** | `threejs` | `src/client/components/lab/ThreeSignalWorld.tsx` | **Installed & Applied (`three@0.188.0`, lazy)** — Interactive 3D signal helix/sphere with capped DPR, resize, proper disposal, WebGL fallback |
| **Worlds** | `cloud-lab` | `src/client/components/lab/CloudLabCanvas.tsx` | **Applied (lazy chunk)** — Real-time WebGL2 volumetric ray-marched clouds with 4 lighting rigs (`gold`, `moonlit`, `silver`, `overcast`) & cutaway slice slider |
| **Worlds** | `pixelcore` | `src/client/components/lab/PixelCoreScene.tsx` | **Applied (lazy chunk)** — Integer `240×135` deferred-lit procedural WebGL2 pixel scene with `Final`/`Albedo`/`Normal`/`Light` view switches & seeded PRNG |
| **Worlds** | `anatomy` | `src/client/components/lab/AnatomyGaugeFigure.tsx` | **Applied (lazy chunk)** — Interactive isometric SVG calibration rig with four-tone shading, knurled knob, coil spring, dial needle driven by live audited accuracy, and `Fig 1` plate framing |

### Opt-In Tailwind v4 Registry Commands (When Ready)

If you later migrate `cloudflare/wingo-web` to Tailwind CSS v4 + `@/` path alias + `components.json`:

```bash
# shadcn + liquid-glass (note: @ui-sdk/* is beta; re-run npm audit after installing)
npx shadcn@4.24.1 add https://liquidglass.onemorethink.dev/r/card.json
npx shadcn@4.24.1 add https://liquidglass.onemorethink.dev/r/tabs.json

# @looseleaf hand-drawn registry
npx shadcn@latest add @looseleaf/button @looseleaf/card
```
