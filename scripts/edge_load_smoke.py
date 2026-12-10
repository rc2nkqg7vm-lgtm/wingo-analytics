"""On-demand concurrency and latency smoke check for the WinGo Cloudflare Edge gateway."""

from __future__ import annotations

import argparse
import asyncio
import statistics
import time

import httpx


async def run_smoke(base_url: str, requests: int = 12, concurrency: int = 4) -> int:
    clean_base = base_url.rstrip("/")
    sem = asyncio.Semaphore(max(1, concurrency))
    latencies_ms: list[float] = []
    status_counts: dict[int, int] = {}
    corr_present = 0

    async with httpx.AsyncClient(timeout=10.0) as client:
        health_r = await client.get(f"{clean_base}/api/health")
        print(
            f"HEALTH status={health_r.status_code} "
            f"cid={health_r.headers.get('X-Correlation-ID', '-')} "
            f"body={health_r.text.strip()}"
        )
        if health_r.status_code != 200:
            return 1

        async def _hit() -> None:
            nonlocal corr_present
            async with sem:
                t0 = time.perf_counter()
                r = await client.get(f"{clean_base}/api/public/live")
                dt_ms = (time.perf_counter() - t0) * 1000.0
                latencies_ms.append(dt_ms)
                status_counts[r.status_code] = status_counts.get(r.status_code, 0) + 1
                if r.headers.get("X-Correlation-ID"):
                    corr_present += 1

        await asyncio.gather(*[_hit() for _ in range(max(1, requests))])

    ordered = sorted(latencies_ms)
    p50 = statistics.median(ordered) if ordered else 0.0
    p95 = ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))] if ordered else 0.0
    print(
        f"LOAD_SMOKE requests={requests} statuses={status_counts} "
        f"p50_ms={p50:.1f} p95_ms={p95:.1f} correlation_headers={corr_present}/{requests}"
    )
    ok_200 = status_counts.get(200, 0)
    return 0 if ok_200 == requests and corr_present == requests else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke-test WinGo Edge Worker latency & headers")
    parser.add_argument(
        "--url",
        default="https://wingo-web.raghvendrajaiswal1234.workers.dev",
        help="Deployed edge URL to probe",
    )
    parser.add_argument("--requests", type=int, default=12, help="Number of /api/public/live requests")
    parser.add_argument("--concurrency", type=int, default=4, help="Concurrent request limit")
    args = parser.parse_args()
    return asyncio.run(run_smoke(args.url, requests=args.requests, concurrency=args.concurrency))


if __name__ == "__main__":
    raise SystemExit(main())
