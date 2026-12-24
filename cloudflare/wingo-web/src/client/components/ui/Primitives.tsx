import type { ReactNode } from "react";

/* Semantic data-slot UI primitives aligned with shadcn/ui composition conventions.
 * No Tailwind dependency; styles resolve through src/client/styles.css tokens.
 */

export function Card({ children, className = "" }: { children: ReactNode; className?: string }) {
	return (
		<section data-slot="card" className={`wg-card ${className}`.trim()}>
			{children}
		</section>
	);
}

export function CardHeader({ children, className = "" }: { children: ReactNode; className?: string }) {
	return (
		<div
			data-slot="card-header"
			className={className}
			style={{ display: "flex", flexDirection: "column", gap: 4, marginBottom: 12 }}
		>
			{children}
		</div>
	);
}

export function CardTitle({ children }: { children: ReactNode }) {
	return (
		<h3
			data-slot="card-title"
			style={{ margin: 0, fontSize: "1rem", fontWeight: 600, color: "var(--wg-text)" }}
		>
			{children}
		</h3>
	);
}

export function CardDescription({ children }: { children: ReactNode }) {
	return (
		<p data-slot="card-description" className="wg-sub">
			{children}
		</p>
	);
}

export function CardContent({ children }: { children: ReactNode }) {
	return <div data-slot="card-content">{children}</div>;
}

export function Badge({ children, className = "" }: { children: ReactNode; className?: string }) {
	return (
		<span data-slot="badge" className={`wg-badge ${className}`.trim()}>
			{children}
		</span>
	);
}

export function Alert({
	children,
	tone = "neutral",
}: {
	children: ReactNode;
	tone?: "neutral" | "warning" | "danger";
}) {
	const style =
		tone === "danger"
			? {
					background: "rgba(220, 38, 38, 0.05)",
					borderColor: "rgba(220, 38, 38, 0.22)",
					color: "var(--wg-danger-ink)",
				}
			: tone === "warning"
				? {
						background: "rgba(180, 83, 9, 0.06)",
						borderColor: "rgba(180, 83, 9, 0.22)",
						color: "var(--wg-warning-ink)",
					}
				: {
						background: "var(--wg-bg)",
						borderColor: "var(--wg-border)",
						color: "var(--wg-text-secondary)",
					};
	return (
		<div
			data-slot="alert"
			role={tone === "danger" ? "alert" : "status"}
			style={{
				padding: "12px 16px",
				borderRadius: 12,
				border: "1px solid",
				fontSize: "0.8125rem",
				lineHeight: 1.45,
				...style,
			}}
		>
			{children}
		</div>
	);
}

export function Separator() {
	return <hr data-slot="separator" className="wg-separator" />;
}
