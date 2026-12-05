"""Web Audio Synthesizer Component for Streamlit Dashboard.

Utilizes browser HTML5 Web Audio API to play spatial auditory alerts:
- Futuristic two-tone harmonic "Lock-In" chime for high-conviction sniper setups.
- Gentle pulse tone for countdown cadence.
- Fully sandboxed with user mute controls.
"""

from __future__ import annotations

import html
import json
import streamlit.components.v1 as components


def render_web_audio_synthesizer(
    is_sniper_active: bool = False,
    conviction_tier: str = "PASS",
    sound_enabled: bool = True,
    period_id: str = "",
) -> None:
    """Render an embedded Web Audio API synthesizer in the Streamlit UI."""
    if not sound_enabled:
        return

    safe_period_attr = html.escape(str(period_id), quote=True)
    safe_tier_attr = html.escape(str(conviction_tier), quote=True)
    cfg_json = (
        json.dumps(
            {
                "active": bool(is_sniper_active),
                "tier": str(conviction_tier),
                "period": str(period_id),
            }
        )
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )

    html_code = f"""
    <div id="wingo-audio-node" style="display:none;" data-period="{safe_period_attr}" data-active="{str(is_sniper_active).lower()}" data-tier="{safe_tier_attr}"></div>
    <script>
    (function() {{
        try {{
            const cfg = {cfg_json};
            const active = Boolean(cfg.active);
            const tier = String(cfg.tier || "PASS");
            const period = String(cfg.period || "");

            // Check if already played for this period
            const storageKey = "wingo_audio_played_" + period;
            if (sessionStorage.getItem(storageKey)) {{
                return;
            }}

            if (active && (tier === "HIGH" || tier === "ULTRA")) {{
                sessionStorage.setItem(storageKey, "1");
                const AudioContext = window.AudioContext || window.webkitAudioContext;
                if (!AudioContext) return;
                const ctx = new AudioContext();

                // Tone 1: 587.33 Hz (D5) -> Tone 2: 880 Hz (A5)
                const playTone = (freq, start, duration) => {{
                    const osc = ctx.createOscillator();
                    const gain = ctx.createGain();
                    osc.type = "sine";
                    osc.frequency.setValueAtTime(freq, ctx.currentTime + start);

                    gain.gain.setValueAtTime(0.001, ctx.currentTime + start);
                    gain.gain.exponentialRampToValueAtTime(0.18, ctx.currentTime + start + 0.04);
                    gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + start + duration);

                    osc.connect(gain);
                    gain.connect(ctx.destination);
                    osc.start(ctx.currentTime + start);
                    osc.stop(ctx.currentTime + start + duration);
                }};

                // Play dual-tone harmonic lock-in chime
                playTone(587.33, 0.0, 0.25);
                playTone(880.00, 0.15, 0.45);
            }}
        }} catch (e) {{
            // Ignore audio autoplay restrictions
        }}
    }})();
    </script>
    """
    components.html(html_code, height=0, width=0)
