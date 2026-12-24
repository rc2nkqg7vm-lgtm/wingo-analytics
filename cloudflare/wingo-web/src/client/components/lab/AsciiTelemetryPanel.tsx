import { Ascii, Banner } from "ascii.rest/react";
import * as radar from "ascii.rest/pieces/radar";
import * as sparkline from "ascii.rest/pieces/sparkline";

export function AsciiTelemetryPanel() {
	return (
		<div className="wg-ascii-box">
			<div style={{ marginBottom: 12, overflowX: "auto" }}>
				<Banner text="WINGO LAB" font="slim" shadow="none" effect="still" />
			</div>
			<div
				style={{
					display: "flex",
					flexWrap: "wrap",
					gap: 24,
					alignItems: "center",
				}}
			>
				<div>
					<div style={{ fontSize: "0.75rem", opacity: 0.72, marginBottom: 4 }}>
						ascii.rest · radar
					</div>
					<Ascii piece={radar} />
				</div>
				<div>
					<div style={{ fontSize: "0.75rem", opacity: 0.72, marginBottom: 4 }}>
						ascii.rest · sparkline
					</div>
					<Ascii piece={sparkline} />
				</div>
			</div>
		</div>
	);
}
