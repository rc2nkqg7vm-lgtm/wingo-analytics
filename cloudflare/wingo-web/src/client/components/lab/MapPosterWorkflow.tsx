import { useState } from "react";

const THEMES = [
	{ name: "blueprint", bg: "#0d253f", road: "#dbeafe", accent: "#60a5fa" },
	{ name: "japanese_ink", bg: "#f4f1ea", road: "#1f2421", accent: "#b91c1c" },
	{ name: "warm_beige", bg: "#f3eadb", road: "#5c4d3c", accent: "#b45309" },
	{ name: "terracotta", bg: "#f7ece4", road: "#7c2d12", accent: "#c2410c" },
	{ name: "forest", bg: "#ecfdf5", road: "#14532d", accent: "#15803d" },
	{ name: "sunset", bg: "#2b192e", road: "#fdba74", accent: "#fb7185" },
] as const;

export function MapPosterWorkflow() {
	const [city, setCity] = useState("Tokyo");
	const [country, setCountry] = useState("Japan");
	const [theme, setTheme] = useState<string>("blueprint");
	const [copied, setCopied] = useState(false);

	const cmd = `uv run ./create_map_poster.py --city "${city.replace(/"/g, "")}" --country "${country.replace(/"/g, "")}" --theme ${theme}`;

	return (
		<div className="wg-card-inset">
			<div className="wg-kicker" style={{ marginBottom: 4 }}>
				MapToPoster · Python OpenStreetMap CLI workflow
			</div>
			<p className="wg-sub" style={{ marginBottom: 12 }}>
				Generates print-ready city posters via <code>originalankur/maptoposter</code> (external OSM fetch — not mocked inside the browser bundle).
			</p>
			<div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
				<label className="wg-sub">
					City
					<input
						className="wg-input"
						value={city}
						onChange={(e) => setCity(e.target.value)}
						style={{ marginTop: 4 }}
					/>
				</label>
				<label className="wg-sub">
					Country
					<input
						className="wg-input"
						value={country}
						onChange={(e) => setCountry(e.target.value)}
						style={{ marginTop: 4 }}
					/>
				</label>
			</div>
			<div className="wg-btn-row" style={{ marginBottom: 12 }}>
				{THEMES.map((t) => (
					<button
						key={t.name}
						type="button"
						className={`wg-btn ${theme === t.name ? "wg-btn-primary" : ""}`}
						onClick={() => setTheme(t.name)}
					>
						<span
							aria-hidden="true"
							style={{
								display: "inline-block",
								width: 8,
								height: 8,
								borderRadius: 2,
								background: t.road,
								border: `1px solid ${t.accent}`,
								marginRight: 6,
							}}
						/>
						{t.name}
					</button>
				))}
			</div>
			<div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
				<pre className="wg-pre" style={{ flex: "1 1 280px", margin: 0 }}>
					{cmd}
				</pre>
				<button
					type="button"
					className="wg-btn"
					onClick={() => {
						void navigator.clipboard?.writeText(cmd).then(() => {
							setCopied(true);
							setTimeout(() => setCopied(false), 1800);
						});
					}}
				>
					{copied ? "Copied" : "Copy command"}
				</button>
			</div>
		</div>
	);
}
