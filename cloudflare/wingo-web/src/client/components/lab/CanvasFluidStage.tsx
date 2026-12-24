import { useEffect, useRef, useState } from "react";

/* Canvas UI WebGL2 fluid refraction overlay stage.
 * Keeps live DOM text selectable and buttons clickable above the canvas,
 * pauses when offscreen via IntersectionObserver, respects prefers-reduced-motion,
 * and falls back cleanly to a static surface if WebGL2 is unavailable.
 */

const VERT = `#version 300 es
in vec2 aPos;
void main() {
  gl_Position = vec4(aPos, 0.0, 1.0);
}`;

const FRAG = `#version 300 es
precision highp float;
uniform vec2 uRes;
uniform float uTime;
uniform vec2 uPointer;
out vec4 outColor;

float wave(vec2 p, float t) {
  return sin(p.x * 3.1 + t * 0.9) * cos(p.y * 2.7 - t * 0.7) * 0.5
       + sin((p.x + p.y) * 2.0 - t * 1.1) * 0.5;
}

void main() {
  vec2 uv = gl_FragCoord.xy / max(uRes, vec2(1.0));
  vec2 p = uv * 2.0 - 1.0;
  p.x *= uRes.x / max(uRes.y, 1.0);

  vec2 ptr = uPointer * 2.0 - 1.0;
  ptr.x *= uRes.x / max(uRes.y, 1.0);
  float dist = length(p - ptr);
  float ripple = sin(dist * 10.0 - uTime * 2.4) * exp(-dist * 1.9);

  float f1 = wave(p + vec2(ripple * 0.14), uTime);
  float f2 = wave(p * 1.4 - vec2(f1 * 0.35), uTime * 0.8);
  float field = clamp(0.5 + 0.35 * f1 + 0.25 * f2 + ripple * 0.18, 0.0, 1.0);

  vec3 deep = vec3(0.055, 0.075, 0.125);
  vec3 mid = vec3(0.095, 0.235, 0.42);
  vec3 hi = vec3(0.24, 0.52, 0.82);
  vec3 col = mix(deep, mid, smoothstep(0.18, 0.72, field));
  col = mix(col, hi, smoothstep(0.68, 1.0, field) * 0.55);
  outColor = vec4(col, 1.0);
}`;

export function CanvasFluidStage({
	period,
	countdownS,
}: {
	period: string;
	countdownS: number;
}) {
	const canvasRef = useRef<HTMLCanvasElement | null>(null);
	const wrapRef = useRef<HTMLDivElement | null>(null);
	const ptrRef = useRef<[number, number]>([0.5, 0.5]);
	const [fallback, setFallback] = useState(false);

	useEffect(() => {
		const canvas = canvasRef.current;
		const wrap = wrapRef.current;
		if (!canvas || !wrap) return;

		const gl = canvas.getContext("webgl2", { antialias: false, powerPreference: "low-power" });
		if (!gl) {
			setFallback(true);
			return;
		}

		const compile = (type: number, src: string) => {
			const s = gl.createShader(type);
			if (!s) return null;
			gl.shaderSource(s, src);
			gl.compileShader(s);
			if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
				gl.deleteShader(s);
				return null;
			}
			return s;
		};

		const vs = compile(gl.VERTEX_SHADER, VERT);
		const fs = compile(gl.FRAGMENT_SHADER, FRAG);
		const prog = gl.createProgram();
		if (!vs || !fs || !prog) {
			setFallback(true);
			return;
		}
		gl.attachShader(prog, vs);
		gl.attachShader(prog, fs);
		gl.linkProgram(prog);
		if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
			setFallback(true);
			return;
		}

		const buf = gl.createBuffer();
		gl.bindBuffer(gl.ARRAY_BUFFER, buf);
		gl.bufferData(
			gl.ARRAY_BUFFER,
			new Float32Array([-1, -1, 3, -1, -1, 3]),
			gl.STATIC_DRAW,
		);
		const loc = gl.getAttribLocation(prog, "aPos");
		gl.enableVertexAttribArray(loc);
		gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);

		const uRes = gl.getUniformLocation(prog, "uRes");
		const uTime = gl.getUniformLocation(prog, "uTime");
		const uPointer = gl.getUniformLocation(prog, "uPointer");

		const reduced = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false;
		let visible = true;
		let raf = 0;

		const resize = () => {
			const dpr = Math.min(window.devicePixelRatio || 1, 2);
			const w = Math.max(1, Math.floor(wrap.clientWidth * dpr));
			const h = Math.max(1, Math.floor(wrap.clientHeight * dpr));
			if (canvas.width !== w || canvas.height !== h) {
				canvas.width = w;
				canvas.height = h;
			}
			gl.viewport(0, 0, w, h);
		};
		resize();

		const draw = (ms: number) => {
			gl.useProgram(prog);
			gl.uniform2f(uRes, canvas.width, canvas.height);
			gl.uniform1f(uTime, reduced ? 1.2 : ms / 1000);
			gl.uniform2f(uPointer, ptrRef.current[0], 1 - ptrRef.current[1]);
			gl.drawArrays(gl.TRIANGLES, 0, 3);
		};

		const loop = (ms: number) => {
			if (!visible) return;
			draw(ms);
			if (!reduced) {
				raf = requestAnimationFrame(loop);
			}
		};

		const io = new IntersectionObserver(
			(entries) => {
				visible = Boolean(entries[0]?.isIntersecting);
				if (visible) {
					cancelAnimationFrame(raf);
					raf = requestAnimationFrame(loop);
				} else {
					cancelAnimationFrame(raf);
				}
			},
			{ threshold: 0.05 },
		);
		io.observe(wrap);
		window.addEventListener("resize", resize);
		draw(1200);

		return () => {
			cancelAnimationFrame(raf);
			io.disconnect();
			window.removeEventListener("resize", resize);
			gl.deleteBuffer(buf);
			gl.deleteProgram(prog);
			gl.deleteShader(vs);
			gl.deleteShader(fs);
		};
	}, []);

	return (
		<div
			ref={wrapRef}
			className="wg-canvas-stage"
			onPointerMove={(e) => {
				const rect = e.currentTarget.getBoundingClientRect();
				if (rect.width > 0 && rect.height > 0) {
					ptrRef.current = [
						(e.clientX - rect.left) / rect.width,
						(e.clientY - rect.top) / rect.height,
					];
				}
			}}
		>
			{!fallback && (
				<canvas
					ref={canvasRef}
					aria-hidden="true"
					style={{ position: "absolute", inset: 0, width: "100%", height: "100%" }}
				/>
			)}
			<div className="wg-canvas-stage-overlay">
				<div style={{ fontSize: "0.75rem", opacity: 0.8, marginBottom: 4 }}>
					Canvas UI · WebGL2 fluid refraction stage
				</div>
				<div className="wg-mono" style={{ fontSize: "1.25rem", fontWeight: 500 }}>
					Period {period || "—"} · {countdownS}s remaining
				</div>
				<p style={{ fontSize: "0.8125rem", opacity: 0.85, margin: "8px 0 0" }}>
					Text remains fully selectable above the GPU shader surface.
					{fallback ? " (Static fallback active: WebGL2 unavailable.)" : ""}
				</p>
			</div>
		</div>
	);
}
