"""
p95 /predict latency measurement — docs/02-trd.md §9.3 / handout stretch 7.2.
500 sequential calls after a 50-request warm-up, method stated so the
number in REPORT.md is evidence, not an unqualified claim.
"""
import argparse
import statistics
import time

import httpx

PAYLOAD = {
    "title": "Bench Item", "genre": "drama", "duration_minutes": 45,
    "upload_time": "2026-08-06T18:30:00Z", "language": "en", "tags": ["bench"],
}


def run(base_url: str, n: int, warmup: int):
    with httpx.Client(base_url=base_url, timeout=10.0) as client:
        for _ in range(warmup):
            client.post("/predict", json=PAYLOAD)

        latencies = []
        for _ in range(n):
            start = time.perf_counter()
            resp = client.post("/predict", json=PAYLOAD)
            latencies.append((time.perf_counter() - start) * 1000)
            resp.raise_for_status()

    latencies.sort()
    p50 = statistics.median(latencies)
    p95 = latencies[int(0.95 * len(latencies)) - 1]
    p99 = latencies[int(0.99 * len(latencies)) - 1]

    print(f"method: {n} sequential POST /predict calls (enrichment off) after {warmup}-request warm-up")
    print(f"n={n} p50={p50:.2f}ms p95={p95:.2f}ms p99={p99:.2f}ms "
          f"min={min(latencies):.2f}ms max={max(latencies):.2f}ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("-n", type=int, default=500)
    parser.add_argument("--warmup", type=int, default=50)
    args = parser.parse_args()
    run(args.url, args.n, args.warmup)
