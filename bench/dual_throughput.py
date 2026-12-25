#!/usr/bin/env python3
"""Measure aggregate output throughput through a gateway without a corpus or engine metrics."""
import argparse
import concurrent.futures
import json
import statistics
import threading
import time
import urllib.error
import urllib.request
import uuid

from http_auth import headers


def request(url, model, tokens, prompt, barrier):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "max_tokens": tokens,
            "chat_template_kwargs": {"reasoning_effort": "off"}}
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers=headers({"Content-Type": "application/json"}))
    barrier.wait(timeout=30)
    started = time.perf_counter()
    with urllib.request.urlopen(req, timeout=1800) as response:
        result = json.load(response)
    completion = result["usage"]["completion_tokens"]
    if not isinstance(completion, int) or completion <= 0:
        raise ValueError("server did not report positive completion_tokens")
    return completion, time.perf_counter() - started, started, time.perf_counter()


def run_group(url, model, tokens, concurrency, run_id, repeat):
    barrier = threading.Barrier(concurrency)
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        jobs = [
            pool.submit(request, url, model, tokens,
                        f"Document {run_id}-{repeat}-{i}. Write a detailed Python module "
                        f"implementing a priority queue for workload {i}, with comprehensive "
                        "tests and examples. Continue for at least 1000 words.", barrier)
            for i in range(concurrency)
        ]
        results = [job.result() for job in jobs]
    elapsed = max(r[3] for r in results) - min(r[2] for r in results)
    total = sum(r[0] for r in results)
    return {"users": concurrency, "completion_tokens": total, "wall_seconds": elapsed,
            "aggregate_tok_s": total / elapsed,
            "median_request_seconds": statistics.median(r[1] for r in results),
            "slowest_request_seconds": max(r[1] for r in results)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--users", default="1,2,4,8,16")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out")
    args = ap.parse_args()
    users = [int(n) for n in args.users.split(",")]
    if any(n < 1 for n in users) or args.reps < 1 or args.max_tokens < 1:
        ap.error("users, reps and max-tokens must be positive")
    run_id = uuid.uuid4().hex
    # Warm up once, then use fresh prompts for each measured request.
    run_group(args.url, args.model, min(args.max_tokens, 64), min(2, max(users)), run_id, -1)
    rows = []
    for n in users:
        group = [run_group(args.url, args.model, args.max_tokens, n, run_id, f"{n}-{i}")
                 for i in range(args.reps)]
        rows.extend(group)
        print(f"{n:3d} concurrent | "
              f"{statistics.mean(r['aggregate_tok_s'] for r in group):8.1f} output tok/s "
              f"(including prefill) | median request "
              f"{statistics.mean(r['median_request_seconds'] for r in group):.2f}s",
              flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()
