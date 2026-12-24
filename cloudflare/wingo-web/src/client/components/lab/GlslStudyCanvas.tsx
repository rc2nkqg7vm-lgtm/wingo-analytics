import { useEffect, useRef, useState } from "react";

/* WebGL2 (#version 300 es) procedural fragment shader following the glsl-studies
 * host contract: uResolution (framebuffer px), uTime (mod 3.0), uLoop (1).
 */

const VERT = `#version 300 es
in vec2 aPos;
void main() {
  gl_Position = vec4(aPos, 0.0, 1.0);
}`;

const FRAG = `#version 300 es
precision highp float;
uniform vec2 uResolution;
uniform float uTime;
uniform int uLoop;
out vec4 fragColor;

const float TAU = 6.28318530718;

// Porcelain / optical interference study
void main() {
  vec2 uv = (gl_FragCoord.xy - 0.5 * uResolution) / max(min(uResolution.x, uResolution.y), 1.0);
  float t = uLoop == 1 ? (uTime / 3.0) * TAU : uTime;

  float r = length(uv);
  float a = atan(uv.y, uv.x);
  float bands = sin(r * 16.0 - t + sin(a * 3.0 + t) * 0.8);
  float rings = cos(r * 11.0 + t * 2.0) * 0.5 + 0.5;
  float mask = smoothstep(0.95, 0.12, r);

  vec3 base = vec3(0.06, 0.08, 0.11);
  vec3 ceramic = vec3(0.82, 0.85, 0.88);
  vec3 glaze = vec3(0.28, 0.54, 0.80);

  vec3 col = mix(base, ceramic, smoothstep(-0.3, 0.85, bands) * 0.55 * mask);
  col += glaze * rings * (1.0 - smoothstep(0.15, 0.72, r)) * 0.35;
  fragColor = vec4(col, 1.0);
}`;

export function GlslStudyCanvas() {
	const canvasRef = useRef<HTMLCanvasElement | null>(null);
	const [fallback, setFallback] = useState(false);

	useEffect(() => {
		const canvas = canvasRef.current;
		if (!canvas) return;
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
		gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
		const loc = gl.getAttribLocation(prog, "aPos");
		gl.enableVertexAttribArray(loc);
		gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);

		const uRes = gl.getUniformLocation(prog, "uResolution");
		const uTime = gl.getUniformLocation(prog, "uTime");
		const uLoop = gl.getUniformLocation(prog, "uLoop");

		const reduced = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false;
		let visible = true;
		let raf = 0;

		const resize = () => {
			const dpr = Math.min(window.devicePixelRatio || 1, 2);
			const w = Math.max(1, Math.floor(canvas.clientWidth * dpr));
			const h = Math.max(1, Math.floor(canvas.clientHeight * dpr));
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
			gl.uniform1f(uTime, reduced ? 1.2 : (ms / 1000) % 3);
			gl.uniform1i(uLoop, 1);
			gl.drawArrays(gl.TRIANGLES, 0, 3);
		};
		const loop = (ms: number) => {
			if (!visible) return;
			draw(ms);
			if (!reduced) raf = requestAnimationFrame(loop);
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
		io.observe(canvas);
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
		<div className="wg-card-inset">
			<div className="wg-kicker" style={{ marginBottom: 8 }}>
				GLSL Studies · #version 300 es optical study (uTime mod 3, uLoop = 1)
			</div>
			{fallback ? (
				<div className="wg-lab-canvas" style={{ display: "flex", alignItems: "center", justifyContent: "center", color: "#cbd5e1", fontSize: "0.8125rem" }}>
					WebGL2 unavailable — static study placeholder
				</div>
			) : (
				<canvas
					ref={canvasRef}
					className="wg-lab-canvas"
					aria-label="Procedural GLSL ES 3.00 optical interference shader study"
				/>
			)}
		</div>
	);
}
