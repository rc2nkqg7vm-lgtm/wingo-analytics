# WinGo Cloudflare Edge, Firebase & 7-Layer Security Runbook

## 1. Prerequisites Installed
- **Node.js LTS (`>= 22.18`)**, **Cloudflare CLI (`cf`)**, **`cloudflared`**, and **`firebase-tools` (`npx -y firebase-tools@latest`)**.
- Owner emails for Cloudflare Zero Trust Access & Admin RBAC:
  - `raghvendrajaiswal1234@gmail.com`
  - `raghvendrajaiswal1429@gmail.com`

## 2. How to Add a Free Zone Domain (Required for Zone WAF, Bot Fight Mode & `studio.<domain>`)
`*.workers.dev` supports DDoS protection, Universal SSL, Turnstile CAPTCHA, Worker `ratelimits`, and One-Click Access, **but does not support Zone WAF Custom Rules, Bot Fight Mode, Page Shield, or named `studio.<domain>` Tunnel hostnames**. To unlock all 7 layers at `$0/mo`:
1. Register a free PSL-supported domain (`dpdns.org` via DigitalPlat, `eu.org`, or GitHub Student Pack `.me`/`.tech`/`.live`).
2. In [Cloudflare Dashboard](https://dash.cloudflare.com) -> **Add a Site** -> choose **Free Plan ($0)** -> point your domain's NS records to Cloudflare's two assigned nameservers.

## 3. How to Create Your Firebase Project ID & Enable Auth
1. Open [Firebase Console](https://console.firebase.google.com) -> **Create a project** -> name it (e.g. `wingo-live-analytics`). Firebase assigns a globally unique Project ID (`<PROJECT_ID>`), OR run via CLI:
   ```powershell
   npx.cmd -y firebase-tools@latest login
   npx.cmd -y firebase-tools@latest projects:create wingo-analytics-1429 --display-name "WinGo Analytics"
   ```
2. In Firebase Console -> **Authentication -> Sign-in method**: enable **Google** and **Email/Password**.
3. Under **Authentication -> Settings -> Authorized domains**: add bare hostnames only (no `https://` or ports): `localhost`, `127.0.0.1`, `<worker>.workers.dev`, and `wingo.<YOUR_DOMAIN>`.
4. Copy your **Web App** `apiKey`, `authDomain`, `projectId` into Vite env vars (`VITE_FIREBASE_API_KEY`, `VITE_FIREBASE_AUTH_DOMAIN`, `VITE_FIREBASE_PROJECT_ID`) and copy your owner `UID` into `OWNER_FIREBASE_UID`.

## 4. Cloudflare 7-Layer Free Zone Security Checklist
1. **SSL/TLS:** Set SSL mode to **Full (Strict)**, enable **Always Use HTTPS**, **Minimum TLS Version 1.2**, **TLS 1.3**, and **HSTS** (`max-age=31536000; includeSubDomains; preload`).
2. **DDoS Protection:** Always-On L3/L4/L7 DDoS mitigation active by default.
3. **Bot Management:** Security -> Bots -> Turn **Bot Fight Mode** ON and Browser Integrity Check ON.
4. **Turnstile CAPTCHA:** Create a Managed Turnstile widget (`wingo.<YOUR_DOMAIN>`, `localhost`, `127.0.0.1`) -> store secret in Worker Secret `TURNSTILE_SECRET` and allowed production hostname (`wingo.<YOUR_DOMAIN>`) in `TURNSTILE_HOSTNAMES`.
5. **Zone Rate Limiting (1 Free Rule):** Security -> WAF -> Rate limiting rules -> Throttle `/api/auth/*` and `/api/admin/*` (`10 req / 10s` per IP -> Managed Challenge / Block). (Worker also enforces `PUBLIC_API_LIMITER` & `AUTH_ADMIN_LIMITER` natively.)
6. **Zone WAF (5 Free Custom Rules):**
   - Rule 1: Block `/docs*`, `/redoc*`, `/openapi.json`, `/.env*`, `/.git*`, `/metrics*`, `/api/v1/*` on `wingo.<YOUR_DOMAIN>`.
   - Rule 2: Block `/admin*` and `/api/admin/*` if `cf-access-jwt-assertion` header is missing.
   - Rule 3: Require Cloudflare Access Service Auth headers on `origin-api.<YOUR_DOMAIN>`.
   - Rule 4: Challenge `POST /api/auth/*` when `Content-Type` is not `application/json`.
   - Rule 5: Challenge empty User-Agent / suspicious automated clients on `/api/*`.
7. **Browser Supply Chain:** **Client-Side Security (Page Shield)** enabled ON in Security -> Page Shield. All JS/CSS/Firebase packages are self-hosted in `dist/` with SHA-384 SRI hashes and strict nonced CSP v3 (zero external CDNs).

## 5. Private Windows Host Runtime Environment (`.env`)
Before running `cloudflared` + local stack:
```powershell
$env:WINGO_PUBLIC_HARDENED = "1"
$env:WINGO_REQUIRE_CF_ACCESS = "1"
$env:WINGO_CF_TEAM_DOMAIN = "https://<YOUR_TEAM>.cloudflareaccess.com"
$env:WINGO_CF_ACCESS_AUD = "<STUDIO_ACCESS_AUD>"
$env:WINGO_OWNER_EMAIL = "raghvendrajaiswal1234@gmail.com,raghvendrajaiswal1429@gmail.com"
$env:WINGO_TUNNEL_SHARED_SECRET = "<RANDOM_64_CHAR_HEX>"
$env:WINGO_EDGE_PUBLISH_URL = "https://wingo.<YOUR_DOMAIN>/internal/publish"
$env:WINGO_EDGE_HMAC_SECRET = "<MATCHING_EDGE_HMAC_SECRET>"
```
