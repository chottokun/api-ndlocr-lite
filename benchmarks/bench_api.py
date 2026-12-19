import argparse
import asyncio
import base64
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import psutil

from benchmarks.common import (
    SAMPLE_IMAGES,
    collect_env_metadata,
    summarize_samples,
    verify_exact_match,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


async def _wait_for_server(base_url: str, timeout_s: float = 90.0) -> None:
    deadline = time.monotonic() + timeout_s
    async with httpx.AsyncClient(base_url=base_url, timeout=5.0) as client:
        while time.monotonic() < deadline:
            try:
                res = await client.get("/health")
                if res.status_code == 200 and res.json().get("engine_ready"):
                    return
            except Exception:
                pass
            await asyncio.sleep(0.25)
    raise TimeoutError(f"Server at {base_url} did not become ready within {timeout_s}s")


def _load_sample_payloads() -> List[Dict[str, Any]]:
    payloads = []
    for sample in SAMPLE_IMAGES:
        raw = sample.path.read_bytes()
        mime = "image/png" if sample.path.suffix.lower() == ".png" else "image/jpeg"
        b64 = base64.b64encode(raw).decode("ascii")
        payloads.append({
            "name": sample.name,
            "filename": sample.path.name,
            "mime": mime,
            "bytes": raw,
            "data_uri": f"data:{mime};base64,{b64}",
        })
    return payloads


async def _bench_single_endpoints(
    client: httpx.AsyncClient,
    payloads: List[Dict[str, Any]],
    golden_default: Optional[Dict[str, Any]],
    repeats: int,
) -> Dict[str, Any]:
    # Test representative heavy (144 lines) & medium (53 lines) & light (6 lines) images
    target_indices = [0, 1, 3]
    results: Dict[str, Any] = {
        "v1_ocr_multipart": {},
        "v1_ocr_base64": {},
        "v1_chat_completions": {},
        "accuracy_failures": [],
    }

    # Warmup
    p0 = payloads[0]
    await client.post("/v1/ocr", files={"file": (p0["filename"], p0["bytes"], p0["mime"])})
    await client.post("/v1/chat/completions", json={
        "model": "ndlocr-lite",
        "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": p0["data_uri"]}}]}],
    })

    for idx in target_indices:
        p = payloads[idx]
        # 1. /v1/ocr multipart
        lat_mp: List[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter_ns()
            r = await client.post("/v1/ocr", files={"file": (p["filename"], p["bytes"], p["mime"])})
            lat_mp.append((time.perf_counter_ns() - t0) / 1e6)
            assert r.status_code == 200, f"multipart failed: {r.status_code} {r.text}"
            if golden_default is not None:
                gate = verify_exact_match(r.json()["pages"][0], golden_default[p["name"]], is_api_page=True)
                if not gate["matched"]:
                    results["accuracy_failures"].append({"endpoint": "v1_ocr_multipart", "sample": p["name"], **gate})
        results["v1_ocr_multipart"][p["name"]] = summarize_samples(lat_mp)

        # 2. /v1/ocr Base64 JSON
        lat_b64: List[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter_ns()
            r = await client.post("/v1/ocr", json={"image": p["data_uri"]})
            lat_b64.append((time.perf_counter_ns() - t0) / 1e6)
            assert r.status_code == 200, f"base64 failed: {r.status_code} {r.text}"
            if golden_default is not None:
                gate = verify_exact_match(r.json()["pages"][0], golden_default[p["name"]], is_api_page=True)
                if not gate["matched"]:
                    results["accuracy_failures"].append({"endpoint": "v1_ocr_base64", "sample": p["name"], **gate})
        results["v1_ocr_base64"][p["name"]] = summarize_samples(lat_b64)

        # 3. /v1/chat/completions
        lat_oai: List[float] = []
        oai_payload = {
            "model": "ndlocr-lite",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "OCR"},
                        {"type": "image_url", "image_url": {"url": p["data_uri"]}},
                    ],
                }
            ],
        }
        for _ in range(repeats):
            t0 = time.perf_counter_ns()
            r = await client.post("/v1/chat/completions", json=oai_payload)
            lat_oai.append((time.perf_counter_ns() - t0) / 1e6)
            assert r.status_code == 200, f"openai failed: {r.status_code} {r.text}"
            if golden_default is not None:
                body = r.json()
                args_json = json.loads(body["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
                gate = verify_exact_match(args_json["pages"][0], golden_default[p["name"]], is_api_page=True)
                if not gate["matched"]:
                    results["accuracy_failures"].append({"endpoint": "v1_chat_completions", "sample": p["name"], **gate})
        results["v1_chat_completions"][p["name"]] = summarize_samples(lat_oai)

    return results


async def _bench_concurrent_mixed(
    client: httpx.AsyncClient,
    payloads: List[Dict[str, Any]],
    golden_default: Optional[Dict[str, Any]],
    concurrency: int,
    total_requests: int,
    server_proc: psutil.Process,
) -> Dict[str, Any]:
    """
    Send `total_requests` concurrent mixed-resolution requests using `concurrency` workers,
    while measuring /health responsiveness and verifying every response against Golden.
    """
    queue: asyncio.Queue[int] = asyncio.Queue()
    for i in range(total_requests):
        queue.put_nowait(i)

    latencies_ms: List[float] = []
    errors: List[str] = []
    consistency_failures: List[Dict[str, Any]] = []
    health_latencies_ms: List[float] = []
    stop_health = asyncio.Event()

    async def worker():
        while True:
            try:
                req_idx = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            p = payloads[req_idx % len(payloads)]
            t0 = time.perf_counter_ns()
            try:
                resp = await client.post(
                    "/v1/ocr",
                    files={"file": (p["filename"], p["bytes"], p["mime"])},
                )
                dt = (time.perf_counter_ns() - t0) / 1e6
                latencies_ms.append(dt)
                if resp.status_code != 200:
                    errors.append(f"req={req_idx} status={resp.status_code}")
                elif golden_default is not None:
                    page = resp.json()["pages"][0]
                    gate = verify_exact_match(page, golden_default[p["name"]], is_api_page=True)
                    if not gate["matched"]:
                        consistency_failures.append({
                            "req_idx": req_idx,
                            "sample": p["name"],
                            **gate,
                        })
            except Exception as exc:
                errors.append(f"req={req_idx} exc={exc!r}")
            finally:
                queue.task_done()

    async def health_poller():
        while not stop_health.is_set():
            t0 = time.perf_counter_ns()
            try:
                r = await client.get("/health")
                if r.status_code == 200:
                    health_latencies_ms.append((time.perf_counter_ns() - t0) / 1e6)
            except Exception:
                pass
            await asyncio.sleep(0.05)

    def _snapshot_proc_stats():
        procs = [server_proc]
        try:
            procs.extend(server_proc.children(recursive=True))
        except psutil.NoSuchProcess:
            pass
        cpu_total = 0.0
        rss_total = 0
        for pr in procs:
            try:
                ct = pr.cpu_times()
                cpu_total += ct.user + ct.system
                rss_total += pr.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        return cpu_total, rss_total

    cpu_used_0, _ = _snapshot_proc_stats()
    wall_t0 = time.perf_counter_ns()
    poller = asyncio.create_task(health_poller())
    workers = [asyncio.create_task(worker()) for _ in range(concurrency)]
    await asyncio.gather(*workers)
    wall_s = (time.perf_counter_ns() - wall_t0) / 1e9
    stop_health.set()
    await poller
    cpu_used_1, rss_bytes = _snapshot_proc_stats()

    cpu_used_s = max(0.0, cpu_used_1 - cpu_used_0)
    rss_mb = rss_bytes / (1024 * 1024)

    return {
        "concurrency": concurrency,
        "total_requests": total_requests,
        "wall_seconds": round(wall_s, 3),
        "throughput_req_per_s": round(total_requests / wall_s, 3) if wall_s > 0 else 0.0,
        "errors": len(errors),
        "error_samples": errors[:5],
        "consistency_checks": total_requests - len(errors),
        "consistency_failures": len(consistency_failures),
        "consistency_failure_samples": consistency_failures[:5],
        "latency": summarize_samples(latencies_ms),
        "health_during_load": summarize_samples(health_latencies_ms),
        "server_cpu_pct": round((cpu_used_s / wall_s) * 100.0, 1) if wall_s > 0 else 0.0,
        "server_rss_mb": round(rss_mb, 2),
    }


async def _bench_async_jobs_under_load(
    client: httpx.AsyncClient,
    payloads: List[Dict[str, Any]],
    golden_default: Optional[Dict[str, Any]],
    num_jobs: int = 8,
) -> Dict[str, Any]:
    """Submit `num_jobs` async jobs concurrently and poll until all complete."""
    submit_lat_ms: List[float] = []
    poll_lat_ms: List[float] = []
    e2e_lat_ms: List[float] = []
    consistency_failures: List[Dict[str, Any]] = []
    errors: List[str] = []

    async def submit_one(i: int):
        p = payloads[i % len(payloads)]
        t0 = time.perf_counter_ns()
        r = await client.post("/v1/ocr/jobs", files={"file": (p["filename"], p["bytes"], p["mime"])})
        dt = (time.perf_counter_ns() - t0) / 1e6
        submit_lat_ms.append(dt)
        if r.status_code != 200:
            errors.append(f"submit {i}: {r.status_code}")
            return None
        return (i, p, r.json()["job_id"], t0)

    submitted = await asyncio.gather(*(submit_one(i) for i in range(num_jobs)))
    active = [item for item in submitted if item is not None]

    async def poll_one(i: int, p: Dict[str, Any], job_id: str, t0: int):
        deadline = time.monotonic() + 180.0
        while time.monotonic() < deadline:
            pt0 = time.perf_counter_ns()
            r = await client.get(f"/v1/ocr/jobs/{job_id}")
            poll_lat_ms.append((time.perf_counter_ns() - pt0) / 1e6)
            if r.status_code != 200:
                errors.append(f"poll {job_id}: {r.status_code}")
                return
            data = r.json()
            if data["status"] == "completed":
                e2e_lat_ms.append((time.perf_counter_ns() - t0) / 1e6)
                if golden_default is not None:
                    page = data["result"]["pages"][0]
                    gate = verify_exact_match(page, golden_default[p["name"]], is_api_page=True)
                    if not gate["matched"]:
                        consistency_failures.append({"job_id": job_id, "sample": p["name"], **gate})
                return
            if data["status"] == "failed":
                errors.append(f"job {job_id} failed: {data.get('error')}")
                return
            await asyncio.sleep(0.1)
        errors.append(f"job {job_id} timed out")

    wall_t0 = time.perf_counter_ns()
    await asyncio.gather(*(poll_one(*item) for item in active))
    wall_s = (time.perf_counter_ns() - wall_t0) / 1e9

    return {
        "num_jobs": num_jobs,
        "wall_seconds": round(wall_s, 3),
        "errors": len(errors),
        "error_samples": errors[:5],
        "consistency_failures": len(consistency_failures),
        "consistency_failure_samples": consistency_failures[:5],
        "submit_latency": summarize_samples(submit_lat_ms),
        "poll_latency": summarize_samples(poll_lat_ms),
        "job_e2e_latency": summarize_samples(e2e_lat_ms),
    }


async def run_api_benchmark(args) -> Dict[str, Any]:
    golden_default = None
    if args.golden and args.golden.exists():
        golden_default = json.loads(args.golden.read_text(encoding="utf-8"))["scenarios"]["default"]

    payloads = _load_sample_payloads()
    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"

    env = os.environ.copy()
    env["PYTHONPATH"] = "."

    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "src.api.main:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--workers",
        str(args.workers),
        "--log-level",
        "warning",
    ]
    print(f"[INFO] Starting uvicorn server on {base_url} (workers={args.workers}) ...")
    # Use DEVNULL instead of unread PIPE so verbose server logs cannot fill the OS pipe buffer and hang
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        await _wait_for_server(base_url)
        print("[INFO] Server ready.")
        server_psutil = psutil.Process(proc.pid)

        limits = httpx.Limits(max_connections=64, max_keepalive_connections=32)
        async with httpx.AsyncClient(base_url=base_url, timeout=180.0, limits=limits) as client:
            print("[INFO] Running Layer 2: Single-request E2E benchmarks ...")
            single_res = await _bench_single_endpoints(
                client, payloads, golden_default, repeats=args.single_repeats
            )

            concurrent_res = []
            for conc in args.concurrency:
                total_reqs = max(conc * 3, 10)
                print(f"[INFO] Running Layer 3: Mixed-resolution concurrency c={conc}, n={total_reqs} ...")
                c_res = await _bench_concurrent_mixed(
                    client, payloads, golden_default, conc, total_reqs, server_psutil
                )
                concurrent_res.append(c_res)
                print(
                    f"  c={conc}: throughput={c_res['throughput_req_per_s']:.3f} req/s | "
                    f"p50={c_res['latency']['median_ms']:.1f}ms p95={c_res['latency']['p95_ms']:.1f}ms | "
                    f"health_p95={c_res['health_during_load']['p95_ms']:.2f}ms | "
                    f"consistency_failures={c_res['consistency_failures']}"
                )

            if args.num_jobs > 0:
                print(f"[INFO] Running Layer 3b: Async jobs workflow (num_jobs={args.num_jobs}) ...")
                jobs_res = await _bench_async_jobs_under_load(
                    client, payloads, golden_default, num_jobs=args.num_jobs
                )
                print(
                    f"  jobs={args.num_jobs}: submit_p95={jobs_res['submit_latency']['p95_ms']:.2f}ms | "
                    f"poll_p95={jobs_res['poll_latency']['p95_ms']:.2f}ms | "
                    f"e2e_median={jobs_res['job_e2e_latency']['median_ms']:.1f}ms | "
                    f"consistency_failures={jobs_res['consistency_failures']}"
                )
            else:
                jobs_res = {"num_jobs": 0, "consistency_failures": 0}
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    total_consistency_failures = (
        len(single_res["accuracy_failures"])
        + sum(c["consistency_failures"] for c in concurrent_res)
        + jobs_res["consistency_failures"]
    )

    return {
        "metadata": collect_env_metadata(),
        "config": {
            "workers": args.workers,
            "single_repeats": args.single_repeats,
            "concurrency": args.concurrency,
            "num_jobs": args.num_jobs,
        },
        "single_endpoints": single_res,
        "concurrent_mixed": concurrent_res,
        "async_jobs": jobs_res,
        "total_accuracy_and_consistency_failures": total_consistency_failures,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Layer 2 & 3: Real HTTP API & concurrency benchmarks.")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--single-repeats", type=int, default=3)
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument("--num-jobs", type=int, default=8)
    parser.add_argument("--golden", type=Path, default=Path("benchmarks/results/golden_baseline.json"))
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results/api_bench.json"))
    parser.add_argument(
        "--allow-consistency-failures",
        action="store_true",
        help="Do not fail exit code on consistency mismatches (used for baseline measurement only).",
    )
    args = parser.parse_args()

    report = asyncio.run(run_api_benchmark(args))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] Saved API benchmark to {args.output}")

    failures = report["total_accuracy_and_consistency_failures"]
    if failures > 0 and not args.allow_consistency_failures:
        print(f"[FAIL] Detected {failures} accuracy/consistency failures!", file=sys.stderr)
        return 2
    print(f"[INFO] Total accuracy/consistency failures: {failures}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
