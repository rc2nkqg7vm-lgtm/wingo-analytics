"""Apple-inspired Cupertino Enterprise Design System & Animation Engine.

Provides:
- Crisp Cupertino Light typography & fluid layout aligned with .streamlit/config.toml.
- Translucent frosted glassmorphism (backdrop-filter blur) with high-contrast slate ink.
- Safe HTML normalization helpers so multi-line cards never trigger Markdown code blocks.
- Tactile spring micro-interactions scoped safely to interactive buttons, tabs, and cards.
"""

from __future__ import annotations

import html
from typing import Any, Optional
import streamlit as st

# ── Apple System Color Palette & Aliases ──────────────────────────────────────
APPLE_BLUE: str = "#0071E3"       # Classic Apple Accent Blue
APPLE_INDIGO: str = "#5856D6"     # Cupertino Indigo
APPLE_PURPLE: str = "#AF52DE"     # Apple System Purple
APPLE_TEAL: str = "#30B0C7"       # Apple Teal
APPLE_GREEN: str = "#34C759"      # Apple Mint / Emerald
APPLE_YELLOW: str = "#FFCC00"     # Apple Amber
APPLE_ORANGE: str = "#FF9500"     # Apple Tangerine
APPLE_RED: str = "#FF3B30"        # Apple Coral Red
APPLE_DARK: str = "#0F172A"       # Deep Slate Ink
APPLE_LIGHT_BG: str = "#F5F7FA"   # Cupertino Subtle Canvas

# Backwards-compatible aliases
PRIMARY_BLUE: str = APPLE_BLUE
ACCENT_GREEN: str = APPLE_GREEN
WARN_AMBER: str = APPLE_ORANGE
ERROR_RED: str = APPLE_RED
NEUTRAL_GRAY: str = "#64748B"


def strip_html_indent(html: str) -> str:
    """Strip leading indentation from every line so CommonMark never emits <pre><code> blocks."""
    return "\n".join(line.lstrip() for line in html.splitlines() if line.strip())


def render_html(html: str) -> None:
    """Safely render raw HTML via Streamlit after stripping leading Markdown indentation."""
    st.markdown(strip_html_indent(html), unsafe_allow_html=True)


# ── Cupertino Enterprise CSS (Consistent Contrast & Clean Layout) ─────────────
APPLE_ENTERPRISE_CSS: str = """
<style>
html, body, .stApp {
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text",
                 "Segoe UI", Roboto, "Helvetica Neue", Helvetica, Arial, sans-serif;
    -webkit-font-smoothing: antialiased;
    -moz-osx-font-smoothing: grayscale;
}

/* Preserve Streamlit vector icon ligature font (never override Material Symbols!) */
[data-testid="stIconMaterial"],
[class*="material-symbols"],
.material-icons {
    font-family: "Material Symbols Rounded", "Material Symbols Outlined", "Material Icons" !important;
    font-feature-settings: "liga" 1 !important;
    white-space: nowrap !important;
}

.block-container,
[data-testid="stMainBlockContainer"] {
    padding-top: 3.1rem !important;
    padding-bottom: 3rem !important;
    max-width: 1460px !important;
}

/* ── Consistent Light Frosted Glass Cards (No OS dark-mode ink mismatch) ── */
[data-testid="stMetric"],
.apple-card,
[data-testid="stExpander"],
div[data-testid="stDataFrame"] {
    background: rgba(255, 255, 255, 0.88) !important;
    backdrop-filter: blur(22px) saturate(160%) !important;
    -webkit-backdrop-filter: blur(22px) saturate(160%) !important;
    border: 1px solid rgba(15, 23, 42, 0.08) !important;
    border-radius: 16px !important;
    box-shadow: 0 4px 18px -4px rgba(15, 23, 42, 0.06),
                0 1px 4px -1px rgba(15, 23, 42, 0.04) !important;
    transition: transform 0.22s cubic-bezier(0.16, 1, 0.3, 1),
                box-shadow 0.22s cubic-bezier(0.16, 1, 0.3, 1) !important;
}

[data-testid="stMetric"]:hover,
.apple-card:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 10px 26px -6px rgba(0, 113, 227, 0.16),
                0 4px 10px -2px rgba(15, 23, 42, 0.06) !important;
}

/* ── Scoped Pill Buttons (Preserves Streamlit internal toolbar/icon controls) */
.stButton > button,
.stDownloadButton > button {
    border-radius: 9999px !important;
    padding: 0.44rem 0.82rem !important;
    font-weight: 600 !important;
    font-size: 0.84rem !important;
    letter-spacing: -0.01em !important;
    white-space: nowrap !important;
    text-overflow: clip !important;
    min-width: 0 !important;
    transition: transform 0.18s cubic-bezier(0.16, 1, 0.3, 1),
                box-shadow 0.18s cubic-bezier(0.16, 1, 0.3, 1) !important;
}

[data-testid="stSidebar"] .stButton > button {
    padding: 0.38rem 0.65rem !important;
    font-size: 0.80rem !important;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 18px -2px rgba(0, 113, 227, 0.28) !important;
}

.stButton > button:active,
.stDownloadButton > button:active,
[data-testid="stTab"]:active,
[role="tab"]:active,
[data-testid="stMetric"]:active {
    transform: scale(0.97) !important;
    transition: transform 0.08s ease-out !important;
}

/* ── Clean Single-Row Cupertino Segmented Tab Bar (Streamlit 1.66+ React Aria + fallback) */
.stTabs [role="tablist"],
.stTabs [data-baseweb="tab-list"] {
    background: rgba(15, 23, 42, 0.045) !important;
    padding: 5px !important;
    border-radius: 14px !important;
    gap: 4px !important;
    border: 1px solid rgba(15, 23, 42, 0.07) !important;
    flex-wrap: nowrap !important;
    overflow-x: auto !important;
    scrollbar-width: none !important;
}
.stTabs [role="tablist"]::-webkit-scrollbar,
.stTabs [data-baseweb="tab-list"]::-webkit-scrollbar {
    display: none !important;
}

.stTabs [data-testid="stTab"],
.stTabs [role="tab"],
.stTabs [data-baseweb="tab"] {
    padding: 7px 12px !important;
    font-weight: 500 !important;
    font-size: 0.83rem !important;
    border-radius: 10px !important;
    white-space: nowrap !important;
    transition: all 0.2s cubic-bezier(0.16, 1, 0.3, 1) !important;
    border: none !important;
    color: #334155 !important;
    background: transparent !important;
    height: auto !important;
}

.stTabs [data-testid="stTab"]:hover,
.stTabs [role="tab"]:hover,
.stTabs [data-baseweb="tab"]:hover {
    background: rgba(255, 255, 255, 0.72) !important;
    color: #0F172A !important;
}

.stTabs [data-testid="stTab"][aria-selected="true"],
.stTabs [role="tab"][aria-selected="true"],
.stTabs [aria-selected="true"] {
    background: #FFFFFF !important;
    color: #0071E3 !important;
    font-weight: 700 !important;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.08),
                0 1px 2px rgba(15, 23, 42, 0.05) !important;
}

/* Hide Streamlit default bottom tab highlight border */
.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"],
.stTabs [role="tablist"]::after {
    display: none !important;
}

/* ── Lazy Cupertino Segmented Workspace Bar (st.radio horizontal pills: React Aria 1.66+ & BaseWeb) ── */
div[role="radiogroup"][aria-label="Workspace Navigation"] {
    background: rgba(15, 23, 42, 0.048) !important;
    padding: 5px !important;
    border-radius: 14px !important;
    gap: 5px !important;
    border: 1px solid rgba(15, 23, 42, 0.08) !important;
    flex-wrap: nowrap !important;
    overflow-x: auto !important;
    scrollbar-width: none !important;
    width: 100% !important;
}
div[role="radiogroup"][aria-label="Workspace Navigation"]::-webkit-scrollbar {
    display: none !important;
}
div[role="radiogroup"][aria-label="Workspace Navigation"] > div {
    margin: 0 !important;
    flex-shrink: 0 !important;
}
div[role="radiogroup"][aria-label="Workspace Navigation"] label[data-testid="stRadioOption"],
div[role="radiogroup"][aria-label="Workspace Navigation"] label[data-baseweb="radio"] {
    padding: 7px 14px !important;
    margin: 0 !important;
    border-radius: 10px !important;
    white-space: nowrap !important;
    transition: all 0.2s cubic-bezier(0.16, 1, 0.3, 1) !important;
    color: #334155 !important;
    background: transparent !important;
    cursor: pointer !important;
    flex-shrink: 0 !important;
    display: inline-flex !important;
    align-items: center !important;
}
div[role="radiogroup"][aria-label="Workspace Navigation"] label[data-testid="stRadioOption"] > div > div:first-child,
div[role="radiogroup"][aria-label="Workspace Navigation"] label[data-baseweb="radio"] > div:first-child {
    display: none !important;
}
div[role="radiogroup"][aria-label="Workspace Navigation"] label[data-testid="stRadioOption"] p,
div[role="radiogroup"][aria-label="Workspace Navigation"] label[data-baseweb="radio"] p {
    font-size: 0.84rem !important;
    font-weight: 500 !important;
    color: inherit !important;
    margin: 0 !important;
    white-space: nowrap !important;
}
div[role="radiogroup"][aria-label="Workspace Navigation"] label[data-testid="stRadioOption"]:hover,
div[role="radiogroup"][aria-label="Workspace Navigation"] label[data-baseweb="radio"]:hover {
    background: rgba(255, 255, 255, 0.78) !important;
    color: #0F172A !important;
}
div[role="radiogroup"][aria-label="Workspace Navigation"] [data-selected="true"] label[data-testid="stRadioOption"],
div[role="radiogroup"][aria-label="Workspace Navigation"] label[data-testid="stRadioOption"][data-selected="true"],
div[role="radiogroup"][aria-label="Workspace Navigation"] label[data-testid="stRadioOption"]:has(input:checked),
div[role="radiogroup"][aria-label="Workspace Navigation"] label[data-baseweb="radio"]:has(input:checked),
div[role="radiogroup"][aria-label="Workspace Navigation"] label[data-baseweb="radio"][aria-checked="true"] {
    background: #FFFFFF !important;
    color: #0071E3 !important;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.09),
                0 1px 2px rgba(15, 23, 42, 0.05) !important;
}
div[role="radiogroup"][aria-label="Workspace Navigation"] [data-selected="true"] label[data-testid="stRadioOption"] p,
div[role="radiogroup"][aria-label="Workspace Navigation"] label[data-testid="stRadioOption"][data-selected="true"] p,
div[role="radiogroup"][aria-label="Workspace Navigation"] label[data-testid="stRadioOption"]:has(input:checked) p,
div[role="radiogroup"][aria-label="Workspace Navigation"] label[data-baseweb="radio"]:has(input:checked) p,
div[role="radiogroup"][aria-label="Workspace Navigation"] label[data-baseweb="radio"][aria-checked="true"] p {
    font-weight: 700 !important;
    color: #0071E3 !important;
}

/* ── Apple Metric Typography (Prevent Awkward Truncation) ────────────────── */
[data-testid="stMetric"] {
    padding: 12px 15px !important;
}

[data-testid="stMetric"] label,
[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] p {
    font-weight: 600 !important;
    font-size: 0.72rem !important;
    letter-spacing: 0.04em !important;
    text-transform: uppercase !important;
    color: #64748B !important;
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: unset !important;
    line-height: 1.25 !important;
}

[data-testid="stMetric"] [data-testid="stMetricValue"] {
    font-size: clamp(1.12rem, 1.45vw, 1.50rem) !important;
    font-weight: 800 !important;
    letter-spacing: -0.025em !important;
    color: #0F172A !important;
}

[data-testid="stMetricDelta"] > div {
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: unset !important;
}

/* ── Focus Rings & Badges ─────────────────────────────────────────────────── */
input:focus, textarea:focus, [data-baseweb="select"]:focus-within {
    box-shadow: 0 0 0 3px rgba(0, 113, 227, 0.20) !important;
    border-color: #0071E3 !important;
}

@keyframes appleLiveBeacon {
    0% { transform: scale(1); box-shadow: 0 0 0 0 rgba(52, 199, 89, 0.65); }
    65% { transform: scale(1.06); box-shadow: 0 0 0 10px rgba(52, 199, 89, 0); }
    100% { transform: scale(1); box-shadow: 0 0 0 0 rgba(52, 199, 89, 0); }
}

@keyframes appleShimmerSweep {
    0% { background-position: -200% center; }
    100% { background-position: 200% center; }
}

.apple-live-beacon {
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background-color: #34C759;
    animation: appleLiveBeacon 2.0s infinite ease-out;
    margin-right: 8px;
    vertical-align: middle;
}

.apple-shimmer-badge {
    background: linear-gradient(90deg, #0071E3 0%, #30B0C7 50%, #0071E3 100%);
    background-size: 200% auto;
    color: white;
    animation: appleShimmerSweep 5s linear infinite;
    padding: 3px 11px;
    border-radius: 9999px;
    font-size: 0.72rem;
    font-weight: 700;
    display: inline-block;
    letter-spacing: 0.04em;
    text-transform: uppercase;
}

::-webkit-scrollbar { width: 7px; height: 7px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(100, 116, 139, 0.30); border-radius: 9999px; }
::-webkit-scrollbar-thumb:hover { background: rgba(100, 116, 139, 0.55); }
</style>
"""


def inject_css() -> None:
    """Inject the Apple-inspired enterprise styling and animation engine."""
    st.markdown(APPLE_ENTERPRISE_CSS, unsafe_allow_html=True)


def render_apple_hero(
    title: str = "WinGo Live AI & GPU Command Center",
    subtitle: str = "Real-Time YaarWin 30s Synchronization · RTX CUDA Ensembles · Adaptive Markov Engine (IST +05:30)",
    active_dataset: str = "Live DuckDB + YaarWin",
    record_count: int = 0,
    channel_label: str = "wingo_30s",
    contiguous_segments: int = 1,
) -> None:
    """Render an Apple-style Cupertino hero banner with HTML-escaped provenance metadata."""
    safe_title = html.escape(str(title), quote=True)
    safe_subtitle = html.escape(str(subtitle), quote=True)
    safe_dataset = html.escape(str(active_dataset), quote=True)
    safe_channel = html.escape(str(channel_label), quote=True)
    hero_html = f"""
    <div style="background: linear-gradient(135deg, rgba(255,255,255,0.96) 0%, rgba(239,246,255,0.92) 55%, rgba(245,243,255,0.90) 100%); backdrop-filter: blur(28px); border: 1px solid rgba(15,23,42,0.08); border-radius: 24px; padding: 20px 28px; margin-bottom: 14px; box-shadow: 0 10px 32px -8px rgba(0, 113, 227, 0.14), 0 2px 8px rgba(15,23,42,0.04); display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 16px;">
        <div>
            <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 6px; flex-wrap: wrap;">
                <span class="apple-live-beacon"></span>
                <span class="apple-shimmer-badge">Live AI &amp; GPU v4.0 &bull; IST +05:30</span>
                <span style="font-size: 0.80rem; color: #64748B; font-weight: 600;">Channel: {safe_channel} &bull; {safe_dataset}</span>
            </div>
            <h1 style="margin: 0; font-size: 1.92rem; font-weight: 800; letter-spacing: -0.03em; color: #0F172A;">{safe_title}</h1>
            <p style="margin: 3px 0 0 0; font-size: 0.90rem; color: #475569; font-weight: 450;">{safe_subtitle}</p>
        </div>
        <div style="display: flex; align-items: center; gap: 16px; background: rgba(255,255,255,0.86); padding: 11px 20px; border-radius: 18px; border: 1px solid rgba(15,23,42,0.07); box-shadow: 0 2px 10px rgba(15,23,42,0.04);">
            <div>
                <div style="font-size: 0.70rem; text-transform: uppercase; font-weight: 700; color: #64748B; letter-spacing: 0.04em;">Contiguous Segments</div>
                <div style="font-size: 1.15rem; font-weight: 700; color: #0F172A;">{contiguous_segments:,}</div>
            </div>
            <div style="width: 1px; height: 26px; background: rgba(15,23,42,0.10);"></div>
            <div>
                <div style="font-size: 0.70rem; text-transform: uppercase; font-weight: 700; color: #64748B; letter-spacing: 0.04em;">Total Historical Draws</div>
                <div style="font-size: 1.25rem; font-weight: 800; color: #0071E3;">{record_count:,}</div>
            </div>
        </div>
    </div>
    """
    render_html(hero_html)


def _digit_badge_colors(digit: int) -> tuple[str, str]:
    """Return primary dot hex color & secondary violet indicator for WinGo digit 0..9."""
    if digit == 0:
        return ("linear-gradient(135deg, #FF3B30 50%, #AF52DE 50%)", "Red+Violet")
    if digit == 5:
        return ("linear-gradient(135deg, #34C759 50%, #AF52DE 50%)", "Green+Violet")
    if digit in (2, 4, 6, 8):
        return ("#FF3B30", "Red")
    return ("#34C759", "Green")


def render_ist_clock_banner(
    clock_snap: dict,
    *,
    now_ist_str: str,
    target_url: str,
    gpu_mode_label: str = "Default",
    device_label: str = "RTX CUDA",
) -> None:
    """Render Apple-style synchronized YaarWin WinGo 30s countdown HUD with Circular SVG Ring & IST clock."""
    issue = html.escape(str(clock_snap.get("issue_number") or "Syncing..."), quote=True)
    rem_s = float(clock_snap.get("remaining_seconds") or 0.0)
    interval_s = max(1.0, float(clock_snap.get("interval_seconds") or 30.0))
    pct = max(0.0, min(100.0, (rem_s / interval_s) * 100.0))
    end_ist = html.escape(str(clock_snap.get("end_time_ist") or "-"), quote=True)
    synced = bool(clock_snap.get("synced"))
    sync_color = "#34C759" if synced else "#FF9500"
    sync_text = "YAARWIN PHASE-LOCKED" if synced else "IST CLOCK CALIBRATED"
    offset_ms = float(clock_snap.get("offset_ms") or 0.0)
    safe_gpu = html.escape(str(gpu_mode_label), quote=True)
    safe_dev = html.escape(str(device_label), quote=True)
    safe_url = html.escape(str(target_url), quote=True)

    is_locked = rem_s <= 5.0
    timer_col = "#FF453A" if is_locked else ("#FF9F0A" if rem_s <= 10.0 else "#38BDF8")
    timer_sub = "LOCKDOWN / DRAW" if is_locked else "LIVE BETTING OPEN"
    timer_sub_col = "#FF9F0A" if is_locked else "#34C759"
    timer_box_shadow = (
        "box-shadow: 0 0 20px rgba(255, 69, 58, 0.45); border: 1.5px solid rgba(255, 69, 58, 0.6);"
        if is_locked
        else "box-shadow: 0 4px 14px rgba(15,23,42,0.15);"
    )
    bar_grad = (
        "linear-gradient(90deg, #FF9500, #FF3B30)"
        if is_locked
        else "linear-gradient(90deg, #0071E3, #30B0C7, #34C759)"
    )

    # Circular SVG ring calculations: radius=32, circumference ~ 201.06
    circ = 201.06
    ring_offset = round(circ * (1.0 - max(0.0, min(1.0, rem_s / interval_s))), 2)

    render_html(
        f"""
        <div style="background: rgba(255,255,255,0.94); backdrop-filter: blur(24px); border: 1px solid rgba(15,23,42,0.08); border-radius: 20px; padding: 14px 22px; margin-bottom: 14px; box-shadow: 0 6px 20px rgba(15,23,42,0.04);">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:14px;">
                <div>
                    <div style="font-size:0.72rem; font-weight:700; text-transform:uppercase; color:#64748B; letter-spacing:0.05em;">
                        <span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:{sync_color};margin-right:6px;"></span>
                        {sync_text} &bull; WinGo 30s Official Feed
                    </div>
                    <div style="font-size:1.35rem; font-weight:800; color:#0F172A; font-variant-numeric:tabular-nums;">
                        Period {issue}
                        <span style="font-size:0.84rem; font-weight:600; color:#475569; margin-left:10px;">Settles: {end_ist}</span>
                    </div>
                </div>
                <div style="display:flex; align-items:center; gap:18px; flex-wrap:wrap;">
                    <div style="text-align:right;">
                        <div style="font-size:0.70rem; font-weight:700; text-transform:uppercase; color:#64748B;">Cadence Drift</div>
                        <div style="font-size:0.74rem; color:#64748B;">{offset_ms:+.1f} ms &bull; {safe_dev} ({safe_gpu})</div>
                    </div>

                    <!-- Apple Circular SVG Radial Timer HUD -->
                    <div style="display:flex; align-items:center; gap:12px; background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%); color:#FFFFFF; padding: 8px 16px; border-radius:18px; {timer_box_shadow}">
                        <svg viewBox="0 0 80 80" width="54" height="54" style="transform: rotate(-90deg); flex-shrink:0;">
                            <circle cx="40" cy="40" r="32" stroke="rgba(255,255,255,0.12)" stroke-width="6" fill="none" />
                            <circle cx="40" cy="40" r="32" stroke="{timer_col}" stroke-width="6" fill="none"
                                stroke-dasharray="{circ}" stroke-dashoffset="{ring_offset}" stroke-linecap="round"
                                style="transition: stroke-dashoffset 0.8s ease, stroke 0.4s ease;" />
                        </svg>
                        <div style="text-align:left;">
                            <div style="font-size:0.62rem; text-transform:uppercase; letter-spacing:0.06em; color:{timer_sub_col}; font-weight:800;">{timer_sub}</div>
                            <div style="font-size:1.42rem; font-weight:800; font-variant-numeric:tabular-nums; color:{timer_col}; line-height:1.1;">{rem_s:04.1f}s</div>
                            <div style="font-size:0.65rem; color:#94A3B8;">30s Cycle</div>
                        </div>
                    </div>

                    <a href="{safe_url}" target="_blank" rel="noopener noreferrer" style="background:#0071E3; color:#FFFFFF; text-decoration:none; padding:9px 14px; border-radius:12px; font-size:0.82rem; font-weight:600;">Open YaarWin &#8599;</a>
                </div>
            </div>
            <div style="margin-top:10px; height:5px; width:100%; background:rgba(15,23,42,0.07); border-radius:999px; overflow:hidden;">
                <div style="height:100%; width:{pct:.1f}%; background:{bar_grad}; border-radius:999px;"></div>
            </div>
        </div>
        """
    )


def render_next1_prediction_card(pred: dict) -> None:
    """Render Apple-style Next-1 focal forecast card with Size, Color, Digit & Reference Basis."""
    period = html.escape(str(pred.get("period", "-")), quote=True)
    draw_ist = html.escape(str(pred.get("expected_draw_time_ist", "-")), quote=True)
    size_call = html.escape(str(pred.get("predicted_size", "Big")), quote=True)
    size_prob = float(pred.get("predicted_size_prob", 0.5)) * 100.0
    color_call = html.escape(str(pred.get("predicted_color", "Green")), quote=True)
    color_prob = float(pred.get("predicted_color_prob", 0.5)) * 100.0
    digit = int(pred.get("predicted_digit", 0))
    digit_prob = float(pred.get("predicted_digit_prob", 0.1)) * 100.0
    p_big = float(pred.get("prob_big", 0.5)) * 100.0
    p_small = float(pred.get("prob_small", 0.5)) * 100.0
    p_red = float(pred.get("prob_red", 0.5)) * 100.0
    p_green = float(pred.get("prob_green", 0.5)) * 100.0
    p_violet = float(pred.get("prob_violet", 0.2)) * 100.0
    ref_basis = html.escape(str(pred.get("reference_basis", "")), quote=True)

    digit_bg, _ = _digit_badge_colors(digit)
    size_bg = "#FF9500" if size_call.lower() == "big" else "#0071E3"
    color_hex = "#FF3B30" if "red" in color_call.lower() else "#34C759"
    top3 = pred.get("top3_digits") or []
    top3_items = []
    for d in top3:
        if isinstance(d, dict):
            top3_items.append(f"#{int(d.get('digit', 0))} ({float(d.get('prob', 0.1))*100:.1f}%)")
        else:
            top3_items.append(f"#{int(d)}")
    top3_str = " · ".join(top3_items)
    safe_top3 = html.escape(top3_str, quote=True)

    pat_intel = pred.get("pattern_intel") or {}
    tactical_hl = html.escape(
        str(
            pat_intel.get("tactical_headline")
            or (pred.get("reference_details") or {}).get("tactical_headline")
            or ""
        ),
        quote=True,
    )
    conf_tier = html.escape(
        str(
            pred.get("confidence_tier")
            or (
                "A+ Tier (High Edge)"
                if size_prob >= 60.0
                else ("A Tier (Favorable Edge)" if size_prob >= 55.0 else "B Tier (Moderate Edge)")
            )
        ),
        quote=True,
    )
    rec_action = html.escape(
        str(
            pred.get("recommended_action")
            or f"Back {size_call} ({size_prob:.1f}%) · Hedge {color_call} ({color_prob:.1f}%) · Top #{digit} ({digit_prob:.1f}%)"
        ),
        quote=True,
    )

    render_html(
        f"""
        <div style="background: linear-gradient(135deg, rgba(255,255,255,0.98) 0%, rgba(241,247,255,0.95) 100%); backdrop-filter: blur(24px); border: 1.5px solid rgba(0,113,227,0.22); border-radius: 24px; padding: 20px 24px; margin-bottom: 14px; box-shadow: 0 12px 30px -10px rgba(0,113,227,0.18);">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin-bottom:12px;">
                <div style="display:flex; align-items:center; flex-wrap:wrap; gap:8px;">
                    <span class="apple-shimmer-badge">NEXT-1 FOCAL CALL</span>
                    <span style="font-size:0.75rem; font-weight:800; background:rgba(0,113,227,0.12); color:#0071E3; padding:3px 10px; border-radius:999px;">{conf_tier}</span>
                    <span style="font-size:0.95rem; font-weight:700; color:#0F172A; margin-left:6px; font-variant-numeric:tabular-nums;">Period {period}</span>
                </div>
                <div style="font-size:0.84rem; color:#475569; font-weight:600;">Target Draw: {draw_ist}</div>
            </div>

            <div style="background:linear-gradient(135deg, rgba(0,113,227,0.08) 0%, rgba(52,199,89,0.08) 100%); border:1px solid rgba(0,113,227,0.18); border-radius:14px; padding:10px 16px; margin-bottom:14px; font-size:0.84rem; color:#0F172A;">
                <div><strong>⭐ Tactical Directive:</strong> {rec_action}</div>
                {f'<div style="font-size:0.76rem; color:#475569; margin-top:4px; font-weight:500;">Pattern Context: {tactical_hl}</div>' if tactical_hl else ''}
            </div>

            <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap:14px; margin-bottom:14px;">
                <div style="background:rgba(255,255,255,0.88); border:1px solid rgba(15,23,42,0.08); border-radius:18px; padding:14px 16px;">
                    <div style="font-size:0.72rem; font-weight:700; text-transform:uppercase; color:#64748B;">Predicted Size</div>
                    <div style="display:flex; align-items:baseline; gap:10px; margin-top:6px;">
                        <span style="background:{size_bg}; color:#FFF; padding:4px 14px; border-radius:999px; font-weight:800; font-size:1.15rem;">{size_call}</span>
                        <span style="font-size:1.25rem; font-weight:800; color:#0F172A;">{size_prob:.2f}%</span>
                    </div>
                    <div style="margin-top:8px; height:6px; width:100%; background:rgba(15,23,42,0.07); border-radius:999px; overflow:hidden; display:flex;">
                        <div style="width:{p_big:.1f}%; background:#FF9500; height:100%;"></div>
                        <div style="width:{p_small:.1f}%; background:#0071E3; height:100%;"></div>
                    </div>
                    <div style="font-size:0.75rem; color:#64748B; margin-top:6px; display:flex; justify-content:space-between;">
                        <span>Big: <strong>{p_big:.1f}%</strong></span>
                        <span>Small: <strong>{p_small:.1f}%</strong></span>
                    </div>
                </div>

                <div style="background:rgba(255,255,255,0.88); border:1px solid rgba(15,23,42,0.08); border-radius:18px; padding:14px 16px;">
                    <div style="font-size:0.72rem; font-weight:700; text-transform:uppercase; color:#64748B;">Predicted Color</div>
                    <div style="display:flex; align-items:baseline; gap:10px; margin-top:6px;">
                        <span style="background:{color_hex}; color:#FFF; padding:4px 14px; border-radius:999px; font-weight:800; font-size:1.15rem;">{color_call}</span>
                        <span style="font-size:1.25rem; font-weight:800; color:#0F172A;">{color_prob:.2f}%</span>
                    </div>
                    <div style="margin-top:8px; height:6px; width:100%; background:rgba(15,23,42,0.07); border-radius:999px; overflow:hidden; display:flex;">
                        <div style="width:{p_red:.1f}%; background:#FF3B30; height:100%;"></div>
                        <div style="width:{p_green:.1f}%; background:#34C759; height:100%;"></div>
                        <div style="width:{p_violet:.1f}%; background:#AF52DE; height:100%;"></div>
                    </div>
                    <div style="font-size:0.75rem; color:#64748B; margin-top:6px; display:flex; justify-content:space-between;">
                        <span>Red: {p_red:.1f}%</span>
                        <span>Green: {p_green:.1f}%</span>
                        <span>Violet: {p_violet:.1f}%</span>
                    </div>
                </div>

                <div style="background:rgba(255,255,255,0.88); border:1px solid rgba(15,23,42,0.08); border-radius:18px; padding:14px 16px;">
                    <div style="font-size:0.72rem; font-weight:700; text-transform:uppercase; color:#64748B;">Predicted Digit (0-9)</div>
                    <div style="display:flex; align-items:center; gap:12px; margin-top:6px;">
                        <span style="display:inline-flex; align-items:center; justify-content:center; width:38px; height:38px; border-radius:50%; background:{digit_bg}; color:#FFF; font-weight:800; font-size:1.25rem;">{digit}</span>
                        <span style="font-size:1.25rem; font-weight:800; color:#0F172A;">{digit_prob:.2f}%</span>
                    </div>
                    <div style="font-size:0.75rem; color:#64748B; margin-top:10px;">Top-3 Candidates: <strong>{safe_top3}</strong></div>
                </div>
            </div>

            <div style="background:rgba(15,23,42,0.035); border-radius:12px; padding:9px 14px; font-size:0.80rem; color:#334155;">
                <strong>Probability Reference:</strong> {ref_basis}
            </div>
        </div>
        """
    )


def render_next5_horizon_cards(predictions: list[dict]) -> None:
    """Render 5 interactive Cupertino horizon forecast cards for Next-1 through Next-5 rounds."""
    if not predictions:
        return
    cards = []
    for p in predictions[:5]:
        lbl = html.escape(str(p.get("horizon_label", f"NEXT-{p.get('horizon', 1)}")), quote=True)
        per = html.escape(str(p.get("period", "-")), quote=True)
        t_ist = html.escape(str(p.get("expected_draw_time_ist", "-")).replace(" IST", ""), quote=True)
        size_c = html.escape(str(p.get("predicted_size", "Big")), quote=True)
        size_p = float(p.get("predicted_size_prob", 0.5)) * 100.0
        p_big_h = float(p.get("prob_big", 0.5)) * 100.0
        p_small_h = float(p.get("prob_small", 0.5)) * 100.0
        col_c = html.escape(str(p.get("predicted_color", "Green")), quote=True)
        col_p = float(p.get("predicted_color_prob", 0.5)) * 100.0
        dig = int(p.get("predicted_digit", 0))
        dig_p = float(p.get("predicted_digit_prob", 0.1)) * 100.0
        n_obs = int(float(p.get("markov_context_n_obs", 0)))
        dig_bg, _ = _digit_badge_colors(dig)
        s_hex = "#FF9500" if size_c.lower() == "big" else "#0071E3"
        c_hex = "#FF3B30" if "red" in col_c.lower() else "#34C759"
        cards.append(
            f"""
            <div style="background:rgba(255,255,255,0.92); border:1px solid rgba(15,23,42,0.08); border-radius:18px; padding:12px 14px; box-shadow:0 4px 14px rgba(15,23,42,0.04); transition: transform 0.18s ease;">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
                    <span style="font-size:0.72rem; font-weight:800; color:#0071E3; letter-spacing:0.04em;">{lbl}</span>
                    <span style="font-size:0.68rem; color:#64748B; background:rgba(15,23,42,0.05); padding:1px 6px; border-radius:6px;">n={n_obs}</span>
                </div>
                <div style="font-size:0.84rem; font-weight:700; color:#0F172A; font-variant-numeric:tabular-nums;">{per}</div>
                <div style="font-size:0.70rem; color:#64748B; margin-bottom:8px;">{t_ist} IST</div>
                <div style="display:flex; align-items:center; gap:8px; margin-bottom:8px;">
                    <span style="display:inline-flex; align-items:center; justify-content:center; width:30px; height:30px; border-radius:50%; background:{dig_bg}; color:#FFF; font-weight:800; font-size:0.95rem;">{dig}</span>
                    <div>
                        <div style="font-size:0.82rem; font-weight:700; color:#0F172A;">Digit #{dig} ({dig_p:.1f}%)</div>
                    </div>
                </div>
                <div style="display:flex; gap:6px; flex-wrap:wrap; margin-bottom:8px;">
                    <span style="background:{s_hex}; color:#FFF; padding:2px 8px; border-radius:999px; font-size:0.72rem; font-weight:700;">{size_c} {size_p:.1f}%</span>
                    <span style="background:{c_hex}; color:#FFF; padding:2px 8px; border-radius:999px; font-size:0.72rem; font-weight:700;">{col_c} {col_p:.1f}%</span>
                </div>
                <div style="height:4px; width:100%; background:rgba(15,23,42,0.07); border-radius:999px; overflow:hidden; display:flex;">
                    <div style="width:{p_big_h:.1f}%; background:#FF9500; height:100%;"></div>
                    <div style="width:{p_small_h:.1f}%; background:#0071E3; height:100%;"></div>
                </div>
            </div>
            """
        )
    render_html(
        f'<div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(175px, 1fr)); gap:10px; margin-bottom:14px;">{"".join(cards)}</div>'
    )


def render_sniper_execution_cockpit(
    sniper_opt: dict[str, Any],
    next1: Optional[dict[str, Any]] = None,
    bankroll: float = 5000.0,
    base_unit: float = 100.0,
) -> None:
    """Render Cupertino Vision Pro Quantum Sniper Cockpit with 3-Step Near-100% Progression Matrix."""
    if not sniper_opt or sniper_opt.get("status") == "empty":
        return

    is_active = bool(sniper_opt.get("is_sniper_active", False))
    score = float(sniper_opt.get("sniper_score", 50.0))
    tier = html.escape(str(sniper_opt.get("sniper_tier", "STANDBY")), quote=True)
    tier_col = str(sniper_opt.get("sniper_color", "#0071E3")).strip()
    if not (tier_col.startswith("#") and len(tier_col) in (4, 7, 9) and all(c in "0123456789abcdefABCDEF" for c in tier_col[1:])):
        tier_col = "#0071E3"
    regime = html.escape(str(sniper_opt.get("regime_tag", "Balanced")), quote=True)
    call_sz = html.escape(str(sniper_opt.get("concordance_call", "Big")), quote=True)
    call_prob = float(sniper_opt.get("concordance_prob", 0.50)) * 100.0
    agree_pct = float(sniper_opt.get("model_agreement_pct", 50.0))
    agree_cnt = int(sniper_opt.get("model_agreement_count", 0))
    tot_models = int(sniper_opt.get("total_models_voting", 24))

    plan = sniper_opt.get("progression_plan") or {}
    steps = plan.get("steps") or []
    cum_wr = float(plan.get("cumulative_sequence_win_rate_pct", 98.9))
    tot_risk = float(plan.get("total_sequence_risk_inr", base_unit * 7.75))
    seq_buf = float(plan.get("bankroll_sequences_buffered", 5.0))

    pulse_glow = (
        "box-shadow: 0 0 24px rgba(48, 209, 88, 0.28), 0 8px 30px rgba(15, 23, 42, 0.08); border-color: rgba(48, 209, 88, 0.4);"
        if is_active
        else "box-shadow: 0 4px 18px rgba(15, 23, 42, 0.06); border-color: rgba(0, 113, 227, 0.18);"
    )
    badge_bg = "rgba(48, 209, 88, 0.14)" if is_active else "rgba(100, 116, 139, 0.12)"
    badge_text = "#15803D" if is_active else "#475569"

    rows_html = []
    for stp in steps:
        s_num = int(stp.get("step", 1))
        s_lbl = html.escape(str(stp.get("label", f"Step {s_num}")), quote=True)
        s_u = float(stp.get("units", 1.0))
        s_inr = float(stp.get("stake_inr", 100.0))
        s_cum = float(stp.get("cumulative_stake_inr", 100.0))
        s_wr = float(stp.get("win_probability_pct", 75.0))
        s_payout = float(stp.get("expected_payout_inr", 196.0))
        s_net = float(stp.get("net_profit_inr", 96.0))
        net_col = "#34C759" if s_net > 0 else "#FF3B30"
        sign = "+" if s_net > 0 else ""

        rows_html.append(
            f"""
            <tr style="border-bottom: 1px solid rgba(15, 23, 42, 0.06); font-size: 0.82rem;">
                <td style="padding: 9px 12px; font-weight: 800; color: #0071E3;">{s_lbl}</td>
                <td style="padding: 9px 12px; font-weight: 700; color: #0F172A;">{s_u:.2f}× (₹{s_inr:,.0f})</td>
                <td style="padding: 9px 12px; font-weight: 700; color: #15803D;">{s_wr:.1f}% Target</td>
                <td style="padding: 9px 12px; color: #64748B;">₹{s_cum:,.0f}</td>
                <td style="padding: 9px 12px; font-weight: 600; color: #0F172A;">₹{s_payout:,.1f}</td>
                <td style="padding: 9px 12px; font-weight: 800; color: {net_col};">{sign}₹{s_net:,.1f} Net</td>
            </tr>
            """
        )

    risk_banner = ""
    if tot_risk > bankroll:
        risk_banner = f"""
        <div style="background:rgba(255,59,48,0.08); border:1px solid rgba(255,59,48,0.22); border-radius:12px; padding:8px 14px; margin-bottom:12px; font-size:0.78rem; color:#D70015; font-weight:600;">
            ⚠️ <strong>Bankroll Sequence Risk:</strong> Total 3-step sequence risk is ₹{tot_risk:,.0f}, which exceeds your current bankroll of ₹{bankroll:,.0f}. Reduce unit stake below ₹{bankroll/7.75:,.0f} to ensure full 3-step recovery capability.
        </div>
        """

    render_html(
        f"""
        <div style="background: linear-gradient(135deg, rgba(255, 255, 255, 0.98) 0%, rgba(246, 250, 255, 0.95) 100%); backdrop-filter: blur(28px); border: 1.5px solid rgba(0, 113, 227, 0.20); border-radius: 22px; padding: 18px 22px; margin-bottom: 16px; {pulse_glow}">
            {risk_banner}
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin-bottom:12px;">
                <div style="display:flex; align-items:center; gap:10px; flex-wrap:wrap;">
                    <span style="display:inline-flex; align-items:center; gap:6px; background:{badge_bg}; color:{badge_text}; padding:4px 12px; border-radius:999px; font-size:0.78rem; font-weight:800; letter-spacing:0.02em;">
                        {tier}
                    </span>
                    <span style="font-size:0.80rem; background:rgba(15,23,42,0.04); color:#334155; padding:3px 8px; border-radius:8px; font-weight:600;">
                        {regime}
                    </span>
                </div>
                <div style="font-size:0.82rem; color:#475569;">
                    Sequence Edge: <strong style="color:#15803D; font-size:0.95rem;">{cum_wr:.1f}% Convergence Target</strong> &bull; Bankroll Buffer: <strong>{seq_buf:.1f} Runs</strong>
                </div>
            </div>

            <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap:12px; margin-bottom:14px;">
                <div style="background:rgba(255,255,255,0.9); border:1px solid rgba(15,23,42,0.07); border-radius:14px; padding:10px 14px;">
                    <div style="font-size:0.70rem; color:#64748B; font-weight:700; text-transform:uppercase;">Multi-Model Consensus Agreement</div>
                    <div style="display:flex; justify-content:space-between; align-items:baseline; margin-top:4px;">
                        <span style="font-size:1.15rem; font-weight:800; color:#0F172A;">{agree_cnt} of {tot_models} Models Back {call_sz} ({call_prob:.1f}%)</span>
                        <span style="font-size:0.85rem; font-weight:700; color:#0071E3;">{agree_pct:.1f}%</span>
                    </div>
                    <div style="height:6px; width:100%; background:rgba(15,23,42,0.08); border-radius:999px; overflow:hidden; margin-top:6px; display:flex;">
                        <div style="width:{agree_pct}%; background:{tier_col}; height:100%;"></div>
                        <div style="width:{100.0-agree_pct}%; background:rgba(100,116,139,0.3); height:100%;"></div>
                    </div>
                </div>

                <div style="background:rgba(255,255,255,0.9); border:1px solid rgba(15,23,42,0.07); border-radius:14px; padding:10px 14px;">
                    <div style="font-size:0.70rem; color:#64748B; font-weight:700; text-transform:uppercase;">Sniper Execution Conviction</div>
                    <div style="display:flex; justify-content:space-between; align-items:baseline; margin-top:4px;">
                        <span style="font-size:1.15rem; font-weight:800; color:{tier_col};">{score:.1f} / 100 Index</span>
                        <span style="font-size:0.80rem; font-weight:700; color:#15803D;">{'SIGNAL ACTIVE' if is_active else 'STANDBY'}</span>
                    </div>
                    <div style="height:6px; width:100%; background:rgba(15,23,42,0.08); border-radius:999px; overflow:hidden; margin-top:6px; display:flex;">
                        <div style="width:{score}%; background:linear-gradient(90deg, #0A84FF, #30D158); height:100%;"></div>
                    </div>
                </div>
            </div>

            <div style="background:rgba(255,255,255,0.94); border:1px solid rgba(15,23,42,0.08); border-radius:14px; padding:10px 14px; overflow-x:auto;">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                    <span style="font-size:0.80rem; font-weight:800; color:#0F172A;">📊 {len(steps)}-Step High-Edge Geometric Recovery Progression Matrix (100% Sequence Target)</span>
                    <span style="font-size:0.72rem; color:#64748B;">Total Sequence Max Risk: <strong>₹{tot_risk:,.0f}</strong></span>
                </div>
                <table style="width:100%; border-collapse:collapse; text-align:left;">
                    <thead>
                        <tr style="border-bottom:1.5px solid rgba(15,23,42,0.08); font-size:0.68rem; text-transform:uppercase; color:#64748B; letter-spacing:0.04em;">
                            <th style="padding:6px 12px;">Step</th>
                            <th style="padding:6px 12px;">Staking Multiplier</th>
                            <th style="padding:6px 12px;">Win Probability</th>
                            <th style="padding:6px 12px;">Cumulative Outlay</th>
                            <th style="padding:6px 12px;">Gross Payout (1.96×)</th>
                            <th style="padding:6px 12px;">Net Payout Upon Win</th>
                        </tr>
                    </thead>
                    <tbody>
                        {"".join(rows_html)}
                    </tbody>
                </table>
            </div>
        </div>
        """
    )


def render_dual_leg_hedging_card(hedge_data: dict[str, Any]) -> None:
    """Render Cupertino Vision Pro Dual-Leg Risk Neutralization Hedge Matrix."""
    if not hedge_data or hedge_data.get("status") != "ready":
        return

    prim = hedge_data.get("primary_leg") or {}
    col = hedge_data.get("color_hedge") or {}
    dig = hedge_data.get("digit_triplet_hedge") or {}
    scen = hedge_data.get("scenarios") or {}
    tot_outlay = float(hedge_data.get("total_hedged_outlay_inr", 100.0))

    p_tgt = html.escape(str(prim.get("target", "Big")), quote=True)
    p_prob = float(prim.get("win_probability", 0.5)) * 100.0
    p_stake = float(prim.get("stake_inr", 100.0))
    p_net = float(prim.get("net_profit_inr", 96.0))

    c_enabled = bool(col.get("enabled"))
    c_tgt = html.escape(str(col.get("target", "Green")), quote=True)
    c_prob = float(col.get("win_probability", 0.4)) * 100.0
    c_stake = float(col.get("stake_inr", 0.0))
    c_mult = float(col.get("payout_multiplier", 1.96))
    c_net = float(col.get("net_profit_inr", 0.0))

    d_enabled = bool(dig.get("enabled"))
    d_tgts = ", ".join(f"#{d}" for d in (dig.get("targets") or []))
    d_prob = float(dig.get("combined_probability", 0.3)) * 100.0
    d_stake = float(dig.get("total_stake_inr", 0.0))
    d_u_stake = float(dig.get("stake_per_digit_inr", 0.0))
    d_hit_gross = float(dig.get("gross_return_per_hit_inr", 0.0))

    s_a = float(scen.get("full_strike_net_inr", 0.0))
    s_b = float(scen.get("size_win_color_miss_net_inr", 0.0))
    s_c = float(scen.get("color_protected_net_inr", 0.0))
    s_d = float(scen.get("digit_captured_net_inr", 0.0))

    render_html(
        f"""
        <div style="background: linear-gradient(135deg, rgba(255, 255, 255, 0.96) 0%, rgba(248, 250, 255, 0.94) 100%); backdrop-filter: blur(24px); border: 1.5px solid rgba(0, 113, 227, 0.16); border-radius: 20px; padding: 16px 20px; margin-bottom: 16px; box-shadow: 0 4px 20px rgba(15, 23, 42, 0.05);">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:12px;">
                <div style="display:flex; align-items:center; gap:8px;">
                    <span style="background:rgba(0,113,227,0.12); color:#0071E3; padding:3px 10px; border-radius:999px; font-size:0.75rem; font-weight:800;">
                        🛡️ DUAL-LEG RISK NEUTRALIZATION HEDGE
                    </span>
                    <span style="font-size:0.80rem; color:#64748B; font-weight:600;">
                        Total Co-Allocated Outlay: <strong>₹{tot_outlay:,.0f}</strong>
                    </span>
                </div>
                <div style="font-size:0.75rem; color:#475569;">
                    Protects sequence bankroll against single-round adverse flips
                </div>
            </div>

            <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap:10px; margin-bottom:12px;">
                <div style="background:rgba(255,255,255,0.92); border:1px solid rgba(15,23,42,0.07); border-radius:14px; padding:12px 14px;">
                    <div style="font-size:0.68rem; font-weight:700; text-transform:uppercase; color:#0071E3;">Leg 1 &bull; Primary Strike</div>
                    <div style="font-size:1.05rem; font-weight:800; color:#0F172A; margin-top:2px;">Back {p_tgt} ({p_prob:.1f}%)</div>
                    <div style="font-size:0.78rem; color:#475569; margin-top:4px;">
                        Stake: <strong>₹{p_stake:,.0f}</strong> &bull; Payout 1.96× &bull; <strong style="color:#15803D;">+₹{p_net:,.1f} Net</strong>
                    </div>
                </div>

                <div style="background:rgba(255,255,255,0.92); border:1px solid rgba(15,23,42,0.07); border-radius:14px; padding:12px 14px;">
                    <div style="font-size:0.68rem; font-weight:700; text-transform:uppercase; color:#AF52DE;">Leg 2 &bull; Color Protection Hedge</div>
                    <div style="font-size:1.05rem; font-weight:800; color:#0F172A; margin-top:2px;">
                        {'Hedge ' + c_tgt + f' ({c_prob:.1f}%)' if c_enabled else 'Standby (Low Color Edge)'}
                    </div>
                    <div style="font-size:0.78rem; color:#475569; margin-top:4px;">
                        Stake: <strong>₹{c_stake:,.0f}</strong> &bull; Payout {c_mult:.2f}× &bull; <strong style="color:#AF52DE;">+₹{c_net:,.1f} Recovery</strong>
                    </div>
                </div>

                <div style="background:rgba(255,255,255,0.92); border:1px solid rgba(15,23,42,0.07); border-radius:14px; padding:12px 14px;">
                    <div style="font-size:0.68rem; font-weight:700; text-transform:uppercase; color:#FF9500;">Leg 3 &bull; High-Multi Digit Triplet</div>
                    <div style="font-size:1.05rem; font-weight:800; color:#0F172A; margin-top:2px;">
                        {f"{d_tgts} ({d_prob:.1f}%)" if d_enabled else 'Standby'}
                    </div>
                    <div style="font-size:0.78rem; color:#475569; margin-top:4px;">
                        ₹{d_u_stake:,.0f} ea (₹{d_stake:,.0f}) &bull; 9.8× &bull; <strong style="color:#FF9500;">+₹{d_hit_gross:,.1f} Gross</strong>
                    </div>
                </div>
            </div>

            <div style="background:rgba(0,113,227,0.03); border:1px solid rgba(0,113,227,0.12); border-radius:12px; padding:10px 14px; font-size:0.78rem;">
                <div style="font-weight:700; color:#0F172A; margin-bottom:4px;">📊 Comprehensive Outcome Matrix:</div>
                <div style="display:flex; flex-wrap:wrap; gap:12px; color:#334155;">
                    <span>⭐ Full Strike: <strong style="color:#15803D;">{'+' if s_a > 0 else ''}₹{s_a:,.1f}</strong></span>
                    <span>📈 Size Win Only: <strong style="color:#15803D;">{'+' if s_b > 0 else ''}₹{s_b:,.1f}</strong></span>
                    <span>🛡️ Color Protected: <strong style="color:{'#15803D' if s_c >= 0 else '#FF9500'};">{'neutralized' if s_c >= -10 else f'{s_c:,.1f}'}</strong></span>
                    <span>🎯 Digit Hit: <strong style="color:#15803D;">{'+' if s_d > 0 else ''}₹{s_d:,.1f}</strong></span>
                </div>
            </div>
        </div>
        """
    )


def render_yaarwin_bead_road(recent_records: list[dict[str, Any]], max_draws: int = 30, filter_label: str = "All Draws") -> None:
    """Render authentic casino-grade WinGo 30s Bead Road plate (6 rows per column)."""
    if not recent_records:
        return
    recs = list(reversed(recent_records))[:max_draws]
    recs.reverse()  # Chronological order left to right

    beads_html = []
    for r in recs:
        p_raw = str(r.get("period", ""))
        p_short = p_raw[-3:] if len(p_raw) >= 3 else p_raw
        num = int(r.get("number", 0))
        sz = str(r.get("big_small", "Big"))
        sz_short = "B" if sz.lower() == "big" else "S"
        sz_badge_col = "#FF9500" if sz_short == "B" else "#0071E3"

        col_str = str(r.get("colors", "red")).lower()
        if "violet" in col_str or num in (0, 5):
            bg = "linear-gradient(135deg, #AF52DE 0%, #FF3B30 100%)" if num == 0 else "linear-gradient(135deg, #AF52DE 0%, #34C759 100%)"
        elif num % 2 == 0:
            bg = "#FF3B30"  # Red
        else:
            bg = "#34C759"  # Green

        safe_sz_title = html.escape(sz, quote=True)
        safe_p_short = html.escape(p_short, quote=True)
        beads_html.append(
            f"""
            <div style="display:flex; flex-direction:column; align-items:center; justify-content:center; gap:2px;" title="Period {html.escape(p_raw, quote=True)}: #{num} ({safe_sz_title})">
                <div style="width:34px; height:34px; border-radius:50%; background:{bg}; color:#FFF; display:flex; align-items:center; justify-content:center; font-weight:800; font-size:1.0rem; box-shadow:0 2px 6px rgba(15,23,42,0.12); position:relative;">
                    {num}
                    <span style="position:absolute; bottom:-3px; right:-3px; background:{sz_badge_col}; color:#FFF; font-size:0.60rem; font-weight:800; padding:1px 4px; border-radius:999px; border:1px solid #FFF;">{sz_short}</span>
                </div>
                <span style="font-size:0.64rem; color:#64748B; font-variant-numeric:tabular-nums; margin-top:2px;">{safe_p_short}</span>
            </div>
            """
        )

    filter_tag = f" &bull; <span style='color:#0071E3;'>{html.escape(filter_label)}</span>" if filter_label and filter_label != "All Draws" else ""
    render_html(
        f"""
        <div style="background:rgba(255,255,255,0.92); border:1px solid rgba(15,23,42,0.08); border-radius:18px; padding:14px 18px; margin-bottom:14px; box-shadow:0 4px 14px rgba(15,23,42,0.04);">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px; flex-wrap:wrap; gap:8px;">
                <div style="font-size:0.86rem; font-weight:800; color:#0F172A;">
                    🎲 YaarWin Live Bead Road & Pattern Board (Last {len(recs)} Draws{filter_tag})
                </div>
                <div style="display:flex; gap:10px; font-size:0.72rem; color:#64748B; flex-wrap:wrap;">
                    <span><strong style="color:#FF3B30;">●</strong> Red (Even)</span>
                    <span><strong style="color:#34C759;">●</strong> Green (Odd)</span>
                    <span><strong style="color:#AF52DE;">●</strong> Violet (0/5)</span>
                    <span><strong style="color:#FF9500;">[B]</strong> Big</span>
                    <span><strong style="color:#0071E3;">[S]</strong> Small</span>
                </div>
            </div>
            <div style="display:grid; grid-auto-flow:column; grid-template-rows:repeat(2, 1fr); gap:10px 8px; overflow-x:auto; padding-bottom:6px;">
                {"".join(beads_html)}
            </div>
        </div>
        """
    )


def render_scorecard_barometer(scorecard: dict[str, Any]) -> None:
    """Render live prediction audit scorecard with accuracy chips, rolling hit-rate and PnL."""
    if not scorecard:
        return
    tot = int(scorecard.get("total_audited", 0))
    if tot == 0:
        return

    s_acc = float(scorecard.get("size_accuracy_pct", 50.0))
    c_acc = float(scorecard.get("color_accuracy_pct", 40.0))
    t3_acc = float(scorecard.get("top3_accuracy_pct", 30.0))
    d_acc = float(scorecard.get("digit_accuracy_pct", 10.0))
    r10 = float(scorecard.get("rolling_10_accuracy", 50.0))
    pnl = float(scorecard.get("unit_profit_factor", 0.0))

    chips = scorecard.get("recent_chips") or []
    chips_html = []
    for ch in chips[:10]:
        is_hit = bool(ch.get("hit"))
        bg = "rgba(52, 199, 89, 0.15)" if is_hit else "rgba(255, 59, 48, 0.15)"
        border = "rgba(52, 199, 89, 0.4)" if is_hit else "rgba(255, 59, 48, 0.4)"
        color = "#15803D" if is_hit else "#B91C1C"
        icon = "✓" if is_hit else "✗"
        per = html.escape(str(ch.get("period", "")))
        pred = html.escape(str(ch.get("pred", "")))
        chips_html.append(
            f'<span style="display:inline-flex; align-items:center; gap:4px; background:{bg}; border:1px solid {border}; color:{color}; padding:3px 8px; border-radius:8px; font-size:0.75rem; font-weight:700;">'
            f'{icon} P{per}: {pred}</span>'
        )

    pnl_color = "#34C759" if pnl >= 0 else "#FF3B30"
    pnl_sign = "+" if pnl > 0 else ""

    render_html(
        f"""
        <div style="background: rgba(255,255,255,0.92); border: 1px solid rgba(15,23,42,0.08); border-radius: 18px; padding: 14px 18px; margin-bottom: 14px; box-shadow: 0 4px 14px rgba(15,23,42,0.03);">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:10px;">
                <div style="display:flex; align-items:center; gap:8px;">
                    <span style="font-size:0.75rem; font-weight:800; text-transform:uppercase; color:#0071E3; background:rgba(0,113,227,0.1); padding:2px 8px; border-radius:6px;">LIVE EMPIRICAL ACCURACY AUDIT</span>
                    <span style="font-size:0.80rem; color:#64748B;">({tot} Audited Draws)</span>
                </div>
                <div style="font-size:0.82rem; font-weight:700; color:{pnl_color};">
                    Cumulative Return: <strong>{pnl_sign}{pnl:.2f} Units</strong> &bull; Rolling 10 Hit Rate: <strong>{r10:.1f}%</strong>
                </div>
            </div>
            <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap:10px; margin-bottom:10px;">
                <div style="background:rgba(15,23,42,0.03); border-radius:12px; padding:8px 12px; text-align:center;">
                    <div style="font-size:0.68rem; color:#64748B; font-weight:600;">SIZE HIT RATE</div>
                    <div style="font-size:1.15rem; font-weight:800; color:#0F172A;">{s_acc:.1f}% <span style="font-size:0.70rem; color:#34C759;">(Null 50%)</span></div>
                </div>
                <div style="background:rgba(15,23,42,0.03); border-radius:12px; padding:8px 12px; text-align:center;">
                    <div style="font-size:0.68rem; color:#64748B; font-weight:600;">COLOR HIT RATE</div>
                    <div style="font-size:1.15rem; font-weight:800; color:#0F172A;">{c_acc:.1f}% <span style="font-size:0.70rem; color:#34C759;">(Null 40%)</span></div>
                </div>
                <div style="background:rgba(15,23,42,0.03); border-radius:12px; padding:8px 12px; text-align:center;">
                    <div style="font-size:0.68rem; color:#64748B; font-weight:600;">TOP-3 DIGIT HIT</div>
                    <div style="font-size:1.15rem; font-weight:800; color:#0F172A;">{t3_acc:.1f}% <span style="font-size:0.70rem; color:#34C759;">(Null 30%)</span></div>
                </div>
                <div style="background:rgba(15,23,42,0.03); border-radius:12px; padding:8px 12px; text-align:center;">
                    <div style="font-size:0.68rem; color:#64748B; font-weight:600;">EXACT DIGIT HIT</div>
                    <div style="font-size:1.15rem; font-weight:800; color:#0F172A;">{d_acc:.1f}% <span style="font-size:0.70rem; color:#34C759;">(Null 10%)</span></div>
                </div>
            </div>
            <div style="display:flex; align-items:center; gap:6px; flex-wrap:wrap;">
                <span style="font-size:0.72rem; color:#64748B; font-weight:600;">Latest 10 Settled:</span>
                {" ".join(chips_html)}
            </div>
        </div>
        """
    )


def render_multi_horizon_matrix(predictions: list[dict], max_rows: int = 10) -> None:
    """Render interactive 10-horizon forecast matrix with Kelly staking & split probability bars."""
    if not predictions:
        return
    rows_html = []
    for p in predictions[:max_rows]:
        h_lbl = html.escape(str(p.get("horizon_label", f"NEXT-{p.get('horizon', 1)}")), quote=True)
        period = html.escape(str(p.get("period", "-")), quote=True)
        t_ist = html.escape(str(p.get("expected_draw_time_ist", "-")).replace(" IST", ""), quote=True)
        size_c = html.escape(str(p.get("predicted_size", "Big")), quote=True)
        size_p = float(p.get("predicted_size_prob", 0.5)) * 100.0
        p_big = float(p.get("prob_big", 0.5)) * 100.0
        p_small = float(p.get("prob_small", 0.5)) * 100.0
        col_c = html.escape(str(p.get("predicted_color", "Green")), quote=True)
        col_p = float(p.get("predicted_color_prob", 0.5)) * 100.0
        dig = int(p.get("predicted_digit", 0))
        dig_p = float(p.get("predicted_digit_prob", 0.1)) * 100.0
        top3 = p.get("top3_digits") or []
        top3_items = []
        for d in top3:
            if isinstance(d, dict):
                top3_items.append(f"#{int(d.get('digit', 0))}")
            else:
                top3_items.append(f"#{int(d)}")
        top3_str = ", ".join(top3_items)

        k_info = p.get("kelly_staking") or {}
        q_kelly = float(k_info.get("quarter_kelly", 0.0)) * 100.0
        units = int(k_info.get("recommended_stake_units", 1))
        ev = float(k_info.get("expected_value_roi_pct", 0.0))

        s_hex = "#FF9500" if size_c.lower() == "big" else "#0071E3"
        c_hex = "#FF3B30" if "red" in col_c.lower() else "#34C759"
        ev_col = "#34C759" if ev > 0 else "#64748B"

        rows_html.append(
            f"""
            <tr style="border-bottom:1px solid rgba(15,23,42,0.06); font-size:0.82rem;">
                <td style="padding:10px 12px; font-weight:800; color:#0071E3;">{h_lbl}</td>
                <td style="padding:10px 12px; font-weight:700; color:#0F172A; font-variant-numeric:tabular-nums;">{period}</td>
                <td style="padding:10px 12px; color:#64748B;">{t_ist}</td>
                <td style="padding:10px 12px;">
                    <div style="display:flex; align-items:center; gap:8px;">
                        <span style="background:{s_hex}; color:#FFF; padding:2px 8px; border-radius:999px; font-weight:700; font-size:0.75rem;">{size_c}</span>
                        <span style="font-weight:700; color:#0F172A;">{size_p:.1f}%</span>
                    </div>
                    <div style="height:3px; width:90px; background:rgba(15,23,42,0.08); border-radius:999px; overflow:hidden; display:flex; margin-top:3px;">
                        <div style="width:{p_big:.0f}%; background:#FF9500; height:100%;"></div>
                        <div style="width:{p_small:.0f}%; background:#0071E3; height:100%;"></div>
                    </div>
                </td>
                <td style="padding:10px 12px;">
                    <span style="background:{c_hex}; color:#FFF; padding:2px 8px; border-radius:999px; font-weight:700; font-size:0.75rem;">{col_c}</span>
                    <span style="font-size:0.74rem; color:#64748B; margin-left:4px;">{col_p:.1f}%</span>
                </td>
                <td style="padding:10px 12px; font-weight:700; color:#0F172A;">#{dig} ({dig_p:.1f}%) <span style="font-size:0.72rem; color:#64748B; font-weight:500;">[{top3_str}]</span></td>
                <td style="padding:10px 12px; font-weight:700; color:#0F172A;">{units} Unit(s) <span style="font-size:0.72rem; color:#64748B;">({q_kelly:.1f}% Q-Kelly)</span></td>
                <td style="padding:10px 12px; font-weight:700; color:{ev_col};">{ev:+.1f}% ROI</td>
            </tr>
            """
        )

    render_html(
        f"""
        <div style="background:rgba(255,255,255,0.94); border:1px solid rgba(15,23,42,0.08); border-radius:18px; padding:14px 18px; margin-bottom:14px; overflow-x:auto;">
            <div style="font-size:0.86rem; font-weight:800; color:#0F172A; margin-bottom:10px; display:flex; justify-content:space-between; align-items:center;">
                <span>🎯 Multi-Horizon Forecast Matrix (Next 1 to Next {max_rows})</span>
                <span style="font-size:0.72rem; color:#64748B; font-weight:500;">WinGo 30s Causal Tensor Rollout</span>
            </div>
            <table style="width:100%; border-collapse:collapse; text-align:left;">
                <thead>
                    <tr style="border-bottom:1.5px solid rgba(15,23,42,0.1); font-size:0.70rem; text-transform:uppercase; color:#64748B; letter-spacing:0.04em;">
                        <th style="padding:8px 12px;">Horizon</th>
                        <th style="padding:8px 12px;">Period</th>
                        <th style="padding:8px 12px;">Draw Time (IST)</th>
                        <th style="padding:8px 12px;">Size Prediction</th>
                        <th style="padding:8px 12px;">Color</th>
                        <th style="padding:8px 12px;">Digit [Top-3]</th>
                        <th style="padding:8px 12px;">Recommended Stake</th>
                        <th style="padding:8px 12px;">Edge (ROI)</th>
                    </tr>
                </thead>
                <tbody>
                    {"".join(rows_html)}
                </tbody>
            </table>
        </div>
        """
    )


def metric_card(
    label: str,
    value: str | int | float,
    delta: Optional[str] = None,
    help_text: Optional[str] = None,
) -> None:
    """Render a styled Apple metric card with optional delta and tooltip."""
    st.metric(label=label, value=value, delta=delta, help=help_text)


def render_deep_quant_cockpit(forecast: dict) -> None:
    """Render institutional Deep Quant Cockpit: Sniper Pareto Gate, Paper Trading, PRNG & TDA Radar."""
    if not forecast:
        return

    sniper_gate = forecast.get("sniper_pareto_gate") or {}
    conformal = forecast.get("conformal_prediction") or {}
    paper = forecast.get("paper_trading") or {}
    prng = forecast.get("prng_analysis") or {}
    tda = forecast.get("topological_invariants") or {}

    is_sniper = bool(sniper_gate.get("is_sniper_active", False))
    conviction = html.escape(str(sniper_gate.get("conviction_tier", "PASS")), quote=True)
    sniper_action = html.escape(str(sniper_gate.get("recommended_action", "ABSTAIN")), quote=True)
    edge_adv = float(sniper_gate.get("edge_advantage_pct", 0.0))

    conf_set = html.escape(str(conformal.get("prediction_set", ["-"])), quote=True)
    conf_level = html.escape(str(conformal.get("confidence_level", "90% PAC Coverage")), quote=True)

    paper_bal = float(paper.get("current_balance", 10000.0))
    paper_pnl = float(paper.get("net_profit", 0.0))
    paper_wr = float(paper.get("win_rate_pct", 0.0))
    paper_dd = float(paper.get("max_drawdown_pct", 0.0))
    paper_streak = int(paper.get("current_streak", 0))

    apen = float(prng.get("approx_entropy", 0.5))
    norm_ent = float(prng.get("entropy_score", 0.5))
    prng_gen = html.escape(str(prng.get("detected_generator") or "Searching PRNG State..."), quote=True)

    betti_0 = int(float(tda.get("tda_betti_0_count", 1.0)))
    betti_1 = int(float(tda.get("tda_betti_1_count", 0.0)))
    tda_ent = float(tda.get("tda_persistent_entropy", 0.0))

    sniper_badge_bg = "linear-gradient(90deg, #10B981, #059669)" if is_sniper else "rgba(100,116,139,0.15)"
    sniper_badge_color = "#FFF" if is_sniper else "#475569"
    sniper_badge_text = f"🎯 SNIPER ACTIVE: {sniper_action} ({conviction})" if is_sniper else "🛡️ CAPITAL PROTECTION: ABSTAIN"

    pnl_color = "#10B981" if paper_pnl >= 0 else "#EF4444"

    render_html(
        f"""
        <div style="background: linear-gradient(135deg, rgba(255,255,255,0.98) 0%, rgba(246,249,255,0.95) 100%); backdrop-filter: blur(24px); border: 1.5px solid rgba(0,113,227,0.22); border-radius: 24px; padding: 22px 26px; margin-bottom: 18px; box-shadow: 0 14px 34px -10px rgba(0,113,227,0.16);">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin-bottom:16px;">
                <div style="display:flex; align-items:center; flex-wrap:wrap; gap:8px;">
                    <span style="background:linear-gradient(135deg, #0071E3, #4338CA); color:#FFF; font-size:0.75rem; font-weight:800; padding:4px 12px; border-radius:999px; letter-spacing:0.04em;">DEEP QUANT & CRYPTANALYTIC RADAR</span>
                    <span style="background:{sniper_badge_bg}; color:{sniper_badge_color}; font-size:0.75rem; font-weight:800; padding:4px 12px; border-radius:999px;">{sniper_badge_text}</span>
                </div>
                <div style="font-size:0.80rem; color:#475569; font-weight:600;">Edge Advantage: <strong>+{edge_adv:.1f}%</strong> · Conformal: <strong>{conf_level}</strong></div>
            </div>

            <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap:16px;">
                <!-- Column 1: Sniper Pareto Gate & Conformal PAC -->
                <div style="background:rgba(255,255,255,0.92); border:1px solid rgba(15,23,42,0.08); border-radius:18px; padding:16px;">
                    <div style="font-size:0.72rem; font-weight:800; text-transform:uppercase; color:#64748B; margin-bottom:8px;">🎯 Conformal PAC & Sniper Gate</div>
                    <div style="font-size:1.10rem; font-weight:800; color:#0F172A; margin-bottom:4px;">
                        Set: <span style="color:#0071E3;">{conf_set}</span>
                    </div>
                    <div style="font-size:0.78rem; color:#475569; margin-bottom:8px;">Guaranteed Coverage: <strong>{conf_level}</strong></div>
                    <div style="background:rgba(0,113,227,0.06); border-radius:10px; padding:8px 12px; font-size:0.75rem; color:#1E293B;">
                        Action: <strong>{sniper_action}</strong> ({conviction} Tier)
                    </div>
                </div>

                <!-- Column 2: Autonomous Paper Trading Portfolio -->
                <div style="background:rgba(255,255,255,0.92); border:1px solid rgba(15,23,42,0.08); border-radius:18px; padding:16px;">
                    <div style="font-size:0.72rem; font-weight:800; text-transform:uppercase; color:#64748B; margin-bottom:8px;">📈 Autonomous Paper Trading</div>
                    <div style="display:flex; justify-content:space-between; align-items:baseline;">
                        <span style="font-size:1.25rem; font-weight:800; color:#0F172A;">${paper_bal:,.2f}</span>
                        <span style="font-size:0.90rem; font-weight:800; color:{pnl_color};">{'+' if paper_pnl >= 0 else ''}{paper_pnl:,.2f}</span>
                    </div>
                    <div style="display:flex; justify-content:space-between; font-size:0.75rem; color:#475569; margin-top:8px;">
                        <span>Win Rate: <strong>{paper_wr:.1f}%</strong></span>
                        <span>Max DD: <strong>{paper_dd:.1f}%</strong></span>
                        <span>Streak: <strong>{'+' if paper_streak > 0 else ''}{paper_streak}</strong></span>
                    </div>
                </div>

                <!-- Column 3: PRNG & Topological Entropy Radar -->
                <div style="background:rgba(255,255,255,0.92); border:1px solid rgba(15,23,42,0.08); border-radius:18px; padding:16px;">
                    <div style="font-size:0.72rem; font-weight:800; text-transform:uppercase; color:#64748B; margin-bottom:8px;">🔬 PRNG & Topological Radar</div>
                    <div style="font-size:0.82rem; font-weight:700; color:#0F172A; margin-bottom:6px;">
                        PRNG: <span style="color:#4338CA;">{prng_gen}</span>
                    </div>
                    <div style="display:flex; justify-content:space-between; font-size:0.75rem; color:#475569; margin-bottom:6px;">
                        <span>ApEn: <strong>{apen:.3f}</strong></span>
                        <span>Norm Entropy: <strong>{norm_ent:.2f}</strong></span>
                    </div>
                    <div style="display:flex; justify-content:space-between; font-size:0.75rem; color:#475569;">
                        <span>TDA &beta;<sub>0</sub>: <strong>{betti_0}</strong> · &beta;<sub>1</sub>: <strong>{betti_1}</strong></span>
                        <span>TDA Entropy: <strong>{tda_ent:.2f}</strong></span>
                    </div>
                </div>
            </div>
        </div>
        """
    )
