import { Component, type ErrorInfo, type ReactNode, StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App.tsx";
import "./styles.css";

interface BoundaryState {
	hasError: boolean;
}

class AppErrorBoundary extends Component<{ children: ReactNode }, BoundaryState> {
	state: BoundaryState = { hasError: false };

	static getDerivedStateFromError(): BoundaryState {
		return { hasError: true };
	}

	componentDidCatch(error: Error, info: ErrorInfo): void {
		console.error("WinGo UI render failure:", error.message, info.componentStack);
	}

	render() {
		if (this.state.hasError) {
			return (
				<main className="wg-shell">
					<section className="wg-card" role="alert">
						<div className="wg-kicker">Recovery Guard</div>
						<h1 className="wg-title">Display encountered an unexpected error</h1>
						<p className="wg-sub">Your edge session and local engine data remain intact.</p>
						<button
							type="button"
							className="wg-btn wg-btn-primary"
							style={{ marginTop: 12 }}
							onClick={() => window.location.reload()}
						>
							Reload Board
						</button>
					</section>
				</main>
			);
		}
		return this.props.children;
	}
}

const rootEl = document.getElementById("root");
if (rootEl) {
	createRoot(rootEl).render(
		<StrictMode>
			<AppErrorBoundary>
				<App />
			</AppErrorBoundary>
		</StrictMode>,
	);
}
