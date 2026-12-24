import { useEffect, useRef, useState } from "react";

/* Cloud Lab inspired real-time WebGL2 volumetric ray-marched sky & cloud canvas.
 * Supports 4 lighting rigs and cutaway slice inspection.
 */

type LightingRig = "gold" | "moonlit" | "silver" | "overcast";

const VERT = `#version 300 es
in vec2 aPos;
void main() {
  gl_Position = vec4(aPos, 0.0, 1.0);
}`;

const FRAG = `#version 300 es
precision highp float;
uniform vec2 uRes;
uniform float uTime;
uniform int uRig;
uniform float uSlice;
out vec4 outColor;

float hash(vec3 p) {
  p = fract(p * 0.3183099 + 0.1);
  p *= 17.0;
  return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
}

float noise(vec3 x) {
  vec3 i = floor(x);
  vec3 f = fract(x);
  f = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(mix(hash(i + vec3(0,0,0)), hash(i + vec3(1,0,0)), f.x),
        mix(hash(i + vec3(0,1,0)), hash(i + vec3(1,1,0)), f.x), f.y),
    mix(mix(hash(i + vec3(0,0,1)), hash(i + vec3(1,0,1)), f.x),
        mix(hash(i + vec3(0,1,1)), hash(i + vec3(1,1,1)), f.x), f.y),
    f.z);
}

float fbm(vec3 p) {
  float v = 0.0;
  float a = 0.5;
  for (int i = 0; i < 4; i++) {
    v += a * noise(p);
    p *= 2.02;
    a *= 0.5;
  }
  return v;
}

void main() {
  vec2 uv = (gl_FragCoord.xy - 0.5 * uRes) / max(uRes.y, 1.0);
  vec3 ro = vec3(0.0, 0.0, -3.2);
  vec3 rd = normalize(vec3(uv, 1.4));

  vec3 skyTop = vec3(0.16, 0.29, 0.48);
  vec3 skyBot = vec3(0.84, 0.72, 0.56);
  vec3 sunCol = vec3(1.0, 0.85, 0.62);
  vec3 shadowCol = vec3(0.32, 0.34, 0.44);
  if (uRig == 1) { // moonlit
    skyTop = vec3(0.03, 0.05, 0.12); skyBot = vec3(0.11, 0.17, 0.30);
    sunCol = vec3(0.62, 0.74, 0.96); shadowCol = vec3(0.06, 0.09, 0.16);
  } else if (uRig == 2) { // silver backlight
    skyTop = vec3(0.18, 0.24, 0.32); skyBot = vec3(0.76, 0.82, 0.88);
    sunCol = vec3(0.95, 0.97, 1.0); shadowCol = vec3(0.28, 0.33, 0.40);
  } else if (uRig == 3) { // overcast
    skyTop = vec3(0.34, 0.38, 0.44); skyBot = vec3(0.66, 0.69, 0.73);
    sunCol = vec3(0.86, 0.88, 0.90); shadowCol = vec3(0.38, 0.41, 0.46);
  }

  vec3 bg = mix(skyBot, skyTop, clamp(uv.y + 0.5, 0.0, 1.0));
  vec3 sunDir = normalize(vec3(0.55, 0.42, 0.55));
  float t = 1.6;
  float alpha = 0.0;
  vec3 acc = vec3(0.0);

  for (int i = 0; i < 20; i++) {
    vec3 p = ro + rd * t;
    float bound = 1.0 - length(p * vec3(0.58, 1.05, 0.65));
    float cut = p.z < mix(-1.8, 1.8, uSlice) ? 1.0 : 0.0;
    float d = (fbm(p * 1.4 + vec3(uTime * 0.12, 0.0, uTime * 0.04)) + bound - 0.52) * cut;
    if (d > 0.02) {
      float occ = fbm((p + sunDir * 0.35) * 1.4 + vec3(uTime * 0.12, 0.0, uTime * 0.04));
      float lit = clamp(1.0 - occ * 0.95, 0.15, 1.0);
      vec3 c = mix(shadowCol, sunCol, lit);
      float stepA = min(d * 0.55, 1.0 - alpha);
      acc += c * stepA;
      alpha += stepA;
      if (alpha > 0.95) break;
    }
    t += 0.16;
  }

  outColor = vec4(mix(bg, acc, clamp(alpha, 0.0, 1.0)), 1.0);
}`;

const RIG_INDEX: Record<LightingRig, number> = {
	gold: 0,
	moonlit: 1,
	silver: 2,
	overcast: 3,
};

export function CloudLabCanvas() {
	const canvasRef = useRef<HTMLCanvasElement | null>(null);
	const [rig, setRig] = useState<LightingRig>("gold");
	const [slice, setSlice] = useState(1.0);
	const [fallback, setFallback] = useState(false);
	const rigRef = useRef(RIG_INDEX.gold);
	const sliceRef = useRef(1.0);

	useEffect(() => {
		rigRef.current = RIG_INDEX[rig];
	}, [rig]);
	useEffect(() => {
		sliceRef.current = slice;
	}, [slice]);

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

		const uRes = gl.getUniformLocation(prog, "uRes");
		const uTime = gl.getUniformLocation(prog, "uTime");
		const uRig = gl.getUniformLocation(prog, "uRig");
		const uSlice = gl.getUniformLocation(prog, "uSlice");

		const reduced = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false;
		let visible = true;
		let raf = 0;

		const resize = () => {
			// Half-res ray march keeps GPU cool and crisp
			const w = Math.max(160, Math.floor(canvas.clientWidth * 0.75));
			const h = Math.max(120, Math.floor(canvas.clientHeight * 0.75));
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
			gl.uniform1f(uTime, reduced ? 2.0 : ms / 1000);
			gl.uniform1i(uRig, rigRef.current);
			gl.uniform1f(uSlice, sliceRef.current);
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
		draw(2000);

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
			<div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8, marginBottom: 8 }}>
				<span className="wg-kicker">Cloud Lab · WebGL2 volumetric sky &amp; section slice</span>
				<div className="wg-btn-row">
					{(["gold", "moonlit", "silver", "overcast"] as const).map((r) => (
						<button
							key={r}
							type="button"
							className={`wg-btn ${rig === r ? "wg-btn-primary" : ""}`}
							onClick={() => setRig(r)}
						>
							{r}
						</button>
					))}
				</div>
			</div>
			{fallback ? (
				<div className="wg-lab-canvas" style={{ display: "flex", alignItems: "center", justifyContent: "center", color: "#cbd5e1", fontSize: "0.8125rem" }}>
					WebGL2 unavailable — volumetric sky skipped
				</div>
			) : (
				<canvas
					ref={canvasRef}
					className="wg-lab-canvas"
					aria-label={`Volumetric cloud simulation using ${rig} lighting rig`}
				/>
			)}
			<label className="wg-sub" style={{ display: "flex", alignItems: "center", gap: 10, marginTop: 8 }}>
				Cutaway slice
				<input
					type="range"
					min="0.25"
					max="1"
					step="0.02"
					value={slice}
					onChange={(e) => setSlice(Number(e.target.value))}
					style={{ flex: 1 }}
				/>
				<span className="wg-mono">{Math.round(slice * 100)}%</span>
			</label>
		</div>
	);
}
