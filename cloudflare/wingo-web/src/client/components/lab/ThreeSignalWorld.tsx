import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import type { PublicDraw } from "../../lib/statsEngine.ts";

export function ThreeSignalWorld({ draws }: { draws: PublicDraw[] }) {
	const hostRef = useRef<HTMLDivElement | null>(null);
	const [fallback, setFallback] = useState(false);

	useEffect(() => {
		const host = hostRef.current;
		if (!host) return;

		let renderer: THREE.WebGLRenderer;
		try {
			renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "low-power" });
		} catch {
			setFallback(true);
			return;
		}

		const width = Math.max(240, host.clientWidth);
		const height = 280;
		renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
		renderer.setSize(width, height);
		renderer.setClearColor(0x0b0d14, 1);
		host.innerHTML = "";
		host.appendChild(renderer.domElement);

		const scene = new THREE.Scene();
		const camera = new THREE.PerspectiveCamera(48, width / height, 0.1, 40);
		camera.position.set(0, 1.4, 5.2);
		camera.lookAt(0, 0, 0);

		const ambient = new THREE.AmbientLight(0xdbeafe, 0.9);
		const key = new THREE.DirectionalLight(0xffffff, 1.2);
		key.position.set(4, 5, 4);
		scene.add(ambient, key);

		const group = new THREE.Group();
		scene.add(group);

		// Subtle reference ring
		const ringGeo = new THREE.TorusGeometry(1.75, 0.018, 12, 72);
		const ringMat = new THREE.MeshBasicMaterial({ color: 0x334155 });
		const ring = new THREE.Mesh(ringGeo, ringMat);
		ring.rotation.x = Math.PI / 2;
		group.add(ring);

		// Plot recent settled draws along a probability helix
		const items = draws.slice(-24);
		const count = Math.max(12, items.length);
		const sphereGeo = new THREE.SphereGeometry(0.11, 16, 16);
		const matBig = new THREE.MeshStandardMaterial({ color: 0x3b82f6, roughness: 0.35, metalness: 0.15 });
		const matSmall = new THREE.MeshStandardMaterial({ color: 0x10b981, roughness: 0.35, metalness: 0.15 });
		const matViolet = new THREE.MeshStandardMaterial({ color: 0x8b5cf6, roughness: 0.3, metalness: 0.2 });

		const meshes: THREE.Mesh[] = [];
		for (let i = 0; i < count; i += 1) {
			const d = items[i];
			const angle = (i / count) * Math.PI * 2;
			const num = d ? d.number : i % 10;
			const y = ((num - 4.5) / 4.5) * 1.15;
			const mat =
				d && (d.number === 0 || d.number === 5 || String(d.color).toLowerCase().includes("violet"))
					? matViolet
					: d && String(d.big_small).toLowerCase() === "big"
						? matBig
						: matSmall;
			const m = new THREE.Mesh(sphereGeo, mat);
			m.position.set(Math.cos(angle) * 1.75, y, Math.sin(angle) * 1.75);
			group.add(m);
			meshes.push(m);
		}

		const reduced = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false;
		const onResize = () => {
			if (!host) return;
			const w = Math.max(240, host.clientWidth);
			camera.aspect = w / height;
			camera.updateProjectionMatrix();
			renderer.setSize(w, height);
		};
		window.addEventListener("resize", onResize);

		if (reduced) {
			group.rotation.y = 0.55;
			renderer.render(scene, camera);
		} else {
			renderer.setAnimationLoop((ms) => {
				group.rotation.y = ms * 0.00045;
				group.rotation.x = Math.sin(ms * 0.0002) * 0.12;
				renderer.render(scene, camera);
			});
		}

		return () => {
			renderer.setAnimationLoop(null);
			window.removeEventListener("resize", onResize);
			ringGeo.dispose();
			ringMat.dispose();
			sphereGeo.dispose();
			matBig.dispose();
			matSmall.dispose();
			matViolet.dispose();
			renderer.dispose();
			if (renderer.domElement.parentElement === host) {
				host.removeChild(renderer.domElement);
			}
		};
	}, [draws]);

	return (
		<div className="wg-card-inset">
			<div className="wg-kicker" style={{ marginBottom: 8 }}>
				Three.js · 3D settled-draw helix (blue Big, emerald Small, violet 0/5)
			</div>
			{fallback ? (
				<div className="wg-lab-canvas" style={{ display: "flex", alignItems: "center", justifyContent: "center", color: "#cbd5e1", fontSize: "0.8125rem" }}>
					WebGL unavailable — 3D scene skipped
				</div>
			) : (
				<div
					ref={hostRef}
					className="wg-lab-canvas"
					aria-label="Interactive Three.js 3D helix encoding the latest settled draws"
				/>
			)}
		</div>
	);
}
