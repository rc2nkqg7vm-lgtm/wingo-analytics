"""Continuous 60FPS Synchronized React 18 Live Countdown Timer & Phase-Lock HUD.

Renders an authentic Apple Cupertino Tahoe timer running client-side at 60 FPS
via requestAnimationFrame, phase-locked with YaarWin's 30-second draw cadence,
featuring an IST millisecond digital clock and Web Audio API crystal chimes.
"""

from __future__ import annotations

import json
from typing import Any
import streamlit.components.v1 as components


def render_continuous_react_timer(
    clock_snap: dict[str, Any],
    *,
    target_url: str = "https://yaarwin1.com/#/saasLottery/WinGo?gameCode=WinGo_30S&lottery=WinGo",
    gpu_mode_label: str = "Default",
    device_label: str = "RTX CUDA",
    height: int = 150,
) -> None:
    """Render the high-precision 60FPS React 18 Client-Side Timer & HUD."""
    issue_number = str(clock_snap.get("issue_number") or "Syncing...")
    offset_ms = float(clock_snap.get("offset_ms") or 0.0)
    synced = bool(clock_snap.get("synced", True))
    interval_s = float(clock_snap.get("interval_seconds") or 30.0)
    end_ist = str(clock_snap.get("end_time_ist") or "-")

    config_json = (
        json.dumps(
            {
                "issueNumber": issue_number,
                "offsetMs": offset_ms,
                "synced": synced,
                "intervalSeconds": interval_s,
                "endIst": end_ist,
                "targetUrl": target_url if str(target_url).strip().lower().startswith(("http://", "https://")) else "https://yaarwin1.com/",
                "gpuModeLabel": gpu_mode_label,
                "deviceLabel": device_label,
            }
        )
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )

    html_code = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>YaarWin Continuous Timer</title>
        <script src="https://unpkg.com/react@18/umd/react.production.min.js"></script>
        <script src="https://unpkg.com/react-dom@18/umd/react-dom.production.min.js"></script>
        <style>
            * {{
                box-sizing: border-box;
                margin: 0;
                padding: 0;
                font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", system-ui, sans-serif;
            }}
            body {{
                background: transparent;
                overflow: hidden;
                padding: 4px 6px;
            }}
            .timer-card {{
                background: linear-gradient(135deg, rgba(255, 255, 255, 0.96) 0%, rgba(248, 250, 255, 0.94) 100%);
                backdrop-filter: blur(28px);
                -webkit-backdrop-filter: blur(28px);
                border: 1.5px solid rgba(0, 113, 227, 0.16);
                border-radius: 20px;
                padding: 12px 20px;
                box-shadow: 0 6px 24px rgba(15, 23, 42, 0.06);
                display: flex;
                flex-direction: column;
                gap: 8px;
            }}
            .top-bar {{
                display: flex;
                justify-content: space-between;
                align-items: center;
                flex-wrap: wrap;
                gap: 10px;
            }}
            .phase-badge {{
                display: inline-flex;
                align-items: center;
                gap: 6px;
                font-size: 0.70rem;
                font-weight: 700;
                text-transform: uppercase;
                letter-spacing: 0.05em;
                color: #64748B;
            }}
            .beacon {{
                width: 8px;
                height: 8px;
                border-radius: 50%;
                background-color: #34C759;
                box-shadow: 0 0 8px rgba(52, 199, 89, 0.8);
                animation: pulse 1.8s infinite ease-out;
            }}
            @keyframes pulse {{
                0% {{ transform: scale(1); opacity: 1; }}
                50% {{ transform: scale(1.3); opacity: 0.6; }}
                100% {{ transform: scale(1); opacity: 1; }}
            }}
            .period-title {{
                font-size: 1.25rem;
                font-weight: 800;
                color: #0F172A;
                font-variant-numeric: tabular-nums;
            }}
            .settle-label {{
                font-size: 0.80rem;
                font-weight: 600;
                color: #64748B;
                margin-left: 8px;
            }}
            .right-controls {{
                display: flex;
                align-items: center;
                gap: 12px;
            }}
            .ist-clock-block {{
                text-align: right;
            }}
            .ist-label {{
                font-size: 0.68rem;
                font-weight: 700;
                text-transform: uppercase;
                color: #64748B;
                letter-spacing: 0.04em;
            }}
            .ist-time {{
                font-size: 0.98rem;
                font-weight: 700;
                color: #0F172A;
                font-variant-numeric: tabular-nums;
            }}
            .drift-lbl {{
                font-size: 0.70rem;
                color: #64748B;
            }}
            .timer-hud-capsule {{
                display: flex;
                align-items: center;
                gap: 10px;
                background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
                color: #FFFFFF;
                padding: 6px 14px;
                border-radius: 16px;
                transition: box-shadow 0.3s ease, border 0.3s ease;
            }}
            .hud-state {{
                font-size: 0.60rem;
                text-transform: uppercase;
                letter-spacing: 0.06em;
                font-weight: 800;
            }}
            .hud-seconds {{
                font-size: 1.35rem;
                font-weight: 800;
                font-variant-numeric: tabular-nums;
                line-height: 1.1;
            }}
            .action-btn {{
                background: #0071E3;
                color: #FFFFFF;
                border: none;
                text-decoration: none;
                padding: 7px 12px;
                border-radius: 10px;
                font-size: 0.78rem;
                font-weight: 600;
                cursor: pointer;
                transition: background 0.2s;
            }}
            .action-btn:hover {{
                background: #005bb5;
            }}
            .mute-btn {{
                background: rgba(15, 23, 42, 0.06);
                border: 1px solid rgba(15, 23, 42, 0.10);
                color: #334155;
                padding: 6px 12px;
                border-radius: 999px;
                font-size: 0.76rem;
                font-weight: 700;
                cursor: pointer;
                display: flex;
                align-items: center;
                gap: 6px;
                transition: all 0.25s cubic-bezier(0.25, 1, 0.5, 1);
            }}
            .mute-btn:hover {{
                transform: scale(1.04);
                background: rgba(15, 23, 42, 0.12);
            }}
            .mute-btn.sound-on {{
                background: rgba(52, 199, 89, 0.12);
                border-color: rgba(52, 199, 89, 0.35);
                color: #15803D;
            }}
            .mute-btn.sound-off {{
                background: rgba(239, 68, 68, 0.10);
                border-color: rgba(239, 68, 68, 0.25);
                color: #DC2626;
            }}
            .progress-track {{
                height: 4px;
                width: 100%;
                background: rgba(15, 23, 42, 0.07);
                border-radius: 999px;
                overflow: hidden;
            }}
            .progress-fill {{
                height: 100%;
                border-radius: 999px;
                transition: width 0.05s linear;
            }}
        </style>
    </head>
    <body>
        <div id="react-timer-root"></div>

        <script>
            const config = {config_json};
            const e = React.createElement;

            // Synthesized Web Audio API Crystal Chime Generator with Robust Mute Lifecycle
            let audioCtx = null;
            let masterGain = null;

            function initAudio() {{
                try {{
                    if (!audioCtx) {{
                        const AudioContextClass = window.AudioContext || window.webkitAudioContext;
                        if (AudioContextClass) {{
                            audioCtx = new AudioContextClass();
                            masterGain = audioCtx.createGain();
                            masterGain.gain.setValueAtTime(0.08, audioCtx.currentTime);
                            masterGain.connect(audioCtx.destination);
                        }}
                    }}
                }} catch (err) {{
                    console.debug("Audio init skipped:", err);
                }}
            }}

            function playChime(freq = 880, duration = 0.25, type = "sine", enabled = true) {{
                try {{
                    if (enabled === false) return;
                    initAudio();
                    if (!audioCtx || audioCtx.state === "suspended") return;

                    const osc = audioCtx.createOscillator();
                    const noteGain = audioCtx.createGain();
                    osc.type = type;
                    osc.frequency.setValueAtTime(freq, audioCtx.currentTime);
                    noteGain.gain.setValueAtTime(0.08, audioCtx.currentTime);
                    noteGain.gain.exponentialRampToValueAtTime(0.0001, audioCtx.currentTime + duration);
                    osc.connect(noteGain);
                    noteGain.connect(masterGain || audioCtx.destination);
                    osc.start();
                    osc.stop(audioCtx.currentTime + duration);
                }} catch (err) {{
                    console.debug("Audio play skipped:", err);
                }}
            }}

            function getSoundPref() {{
                try {{
                    const s = localStorage.getItem("wingo_timer_sound");
                    if (s !== null) return s === "true";
                }} catch (e) {{}}
                try {{
                    const s2 = sessionStorage.getItem("wingo_timer_sound");
                    if (s2 !== null) return s2 === "true";
                }} catch (e) {{}}
                if (window.__WINGO_SOUND_PREF !== undefined) {{
                    return window.__WINGO_SOUND_PREF;
                }}
                return true;
            }}

            function setSoundPref(val) {{
                window.__WINGO_SOUND_PREF = Boolean(val);
                try {{
                    localStorage.setItem("wingo_timer_sound", String(val));
                }} catch (e) {{}}
                try {{
                    sessionStorage.setItem("wingo_timer_sound", String(val));
                }} catch (e) {{}}
            }}

            function LiveTimerHUD() {{
                const [remMs, setRemMs] = React.useState(30000);
                const [soundEnabled, setSoundEnabled] = React.useState(() => getSoundPref());
                const soundEnabledRef = React.useRef(soundEnabled);
                soundEnabledRef.current = soundEnabled;

                const lastChimeRef = React.useRef(-1);

                React.useEffect(() => {{
                    let animFrame;
                    const intervalMs = config.intervalSeconds * 1000;

                    function tick() {{
                        const nowEpoch = Date.now();
                        const calibratedNow = nowEpoch + config.offsetMs;

                        // Exact millisecond cycle remainder
                        const elapsedInCycle = calibratedNow % intervalMs;
                        const remaining = intervalMs - elapsedInCycle;
                        setRemMs(remaining);

                        // Chime alerts at 3s, 2s, 1s, and 0s settle only if enabled
                        const secFloor = Math.floor(remaining / 1000);
                        if (secFloor !== lastChimeRef.current) {{
                            if (soundEnabledRef.current) {{
                                if (secFloor === 3) playChime(587.33, 0.12, "sine", true);
                                else if (secFloor === 2) playChime(659.25, 0.12, "sine", true);
                                else if (secFloor === 1) playChime(880.00, 0.18, "sine", true);
                                else if (secFloor === 0) {{
                                    // Settle harmonic crystal triad
                                    playChime(1046.50, 0.45, "triangle", true);
                                    setTimeout(() => playChime(1318.51, 0.50, "sine", soundEnabledRef.current), 80);
                                }}
                            }}
                            lastChimeRef.current = secFloor;
                        }}

                        animFrame = requestAnimationFrame(tick);
                    }}

                    animFrame = requestAnimationFrame(tick);
                    return () => cancelAnimationFrame(animFrame);
                }}, []);

                const toggleSound = (evt) => {{
                    if (evt) {{
                        try {{
                            evt.preventDefault();
                            evt.stopPropagation();
                        }} catch (e) {{}}
                    }}
                    setSoundEnabled(prev => {{
                        const next = !prev;
                        soundEnabledRef.current = next;
                        setSoundPref(next);
                        try {{
                            if (!next) {{
                                // Instantly suspend AudioContext and mute master gain
                                if (audioCtx && audioCtx.state === "running") {{
                                    audioCtx.suspend();
                                }}
                                if (masterGain && audioCtx) {{
                                    masterGain.gain.setValueAtTime(0, audioCtx.currentTime);
                                }}
                            }} else {{
                                initAudio();
                                if (audioCtx && audioCtx.state === "suspended") {{
                                    audioCtx.resume();
                                }}
                                if (masterGain && audioCtx) {{
                                    masterGain.gain.setValueAtTime(0.08, audioCtx.currentTime);
                                }}
                                playChime(880, 0.12, "sine");
                            }}
                        }} catch (err) {{
                            console.debug("Audio toggle err:", err);
                        }}
                        return next;
                    }});
                }};

                const remSec = (remMs / 1000).toFixed(1);
                const isLocked = remMs <= 5000;
                const isWarning = remMs <= 10000 && remMs > 5000;

                const hudColor = isLocked ? "#FF453A" : (isWarning ? "#FF9F0A" : "#38BDF8");
                const hudSub = isLocked ? "LOCKDOWN / DRAW" : (isWarning ? "SEALING PREDICTIONS" : "LIVE BETTING OPEN");
                const hudSubColor = isLocked ? "#FF9F0A" : "#34C759";
                const hudShadow = isLocked
                    ? "0 0 20px rgba(255, 69, 58, 0.45), 0 0 1px rgba(255, 69, 58, 0.8)"
                    : "0 4px 14px rgba(15, 23, 42, 0.15)";

                const intervalTotalMs = Math.max(1000, config.intervalSeconds * 1000);
                const circ = 201.06;
                const strokeOffset = circ * (1.0 - Math.max(0, Math.min(1, remMs / intervalTotalMs)));
                const pct = (remMs / intervalTotalMs) * 100;
                const progressGrad = isLocked
                    ? "linear-gradient(90deg, #FF9500, #FF3B30)"
                    : "linear-gradient(90deg, #0071E3, #30B0C7, #34C759)";

                return e("div", {{ className: "timer-card" }},
                    e("div", {{ className: "top-bar" }},
                        e("div", null,
                            e("div", {{ className: "phase-badge" }},
                                e("span", {{ className: "beacon" }}),
                                config.synced ? "YAARWIN PHASE-LOCKED" : "IST CLOCK CALIBRATED",
                                " \u2022 WinGo 30s Official Feed"
                            ),
                            e("div", {{ className: "period-title" }},
                                "Period " + config.issueNumber,
                                e("span", {{ className: "settle-label" }}, "Settles: " + config.endIst)
                            )
                        ),
                        e("div", {{ className: "right-controls" }},
                            e("div", {{ className: "ist-clock-block" }},
                                e("div", {{ className: "ist-label" }}, "Cadence Drift"),
                                e("div", {{ className: "drift-lbl" }},
                                    `${{config.offsetMs >= 0 ? "+" : ""}}${{config.offsetMs.toFixed(1)}} ms \u2022 ${{config.deviceLabel}} (${{config.gpuModeLabel}})`
                                )
                            ),
                            e("div", {{
                                className: "timer-hud-capsule",
                                style: {{ boxShadow: hudShadow, border: isLocked ? "1.5px solid rgba(255, 69, 58, 0.6)" : "none" }}
                            }},
                                e("svg", {{ viewBox: "0 0 80 80", width: 50, height: 50, style: {{ transform: "rotate(-90deg)", flexShrink: 0 }} }},
                                    e("circle", {{ cx: 40, cy: 40, r: 32, stroke: "rgba(255,255,255,0.14)", strokeWidth: 6, fill: "none" }}),
                                    e("circle", {{
                                        cx: 40, cy: 40, r: 32,
                                        stroke: hudColor,
                                        strokeWidth: 6,
                                        fill: "none",
                                        strokeDasharray: circ,
                                        strokeDashoffset: strokeOffset,
                                        strokeLinecap: "round"
                                    }})
                                ),
                                e("div", {{ style: {{ textAlign: "left" }} }},
                                    e("div", {{ className: "hud-state", style: {{ color: hudSubColor }} }}, hudSub),
                                    e("div", {{ className: "hud-seconds", style: {{ color: hudColor }} }}, remSec + "s"),
                                    e("div", {{ style: {{ fontSize: "0.62rem", color: "#94A3B8" }} }}, "30s Cycle")
                                )
                            ),
                            e("button", {{
                                className: "mute-btn " + (soundEnabled ? "sound-on" : "sound-off"),
                                onClick: toggleSound,
                                title: soundEnabled ? "Click to mute audio cues" : "Click to enable crystal chimes"
                            }},
                                soundEnabled ? "🔔 Sound ON" : "🔕 Sound OFF"
                            ),
                            e("a", {{ className: "action-btn", href: config.targetUrl, target: "_blank", rel: "noopener noreferrer" }},
                                "Open YaarWin ↗"
                            )
                        )
                    ),
                    e("div", {{ className: "progress-track" }},
                        e("div", {{ className: "progress-fill", style: {{ width: pct + "%", background: progressGrad }} }})
                    )
                );
            }}

            ReactDOM.createRoot(document.getElementById("react-timer-root")).render(e(LiveTimerHUD));
        </script>
    </body>
    </html>
    """
    clean_html = html_code.encode("utf-8", "ignore").decode("utf-8")
    components.html(clean_html, height=height, scrolling=False)
