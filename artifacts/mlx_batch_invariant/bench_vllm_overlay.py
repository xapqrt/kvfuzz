#!/usr/bin/env python3
"""P2B: vllm-metal Overlay Overhead Check (VLLM_BATCH_INVARIANT=0 vs 1 under MLX_BATCH_INVARIANT=1)."""

from __future__ import annotations

import asyncio
import json
import os
import statistics
import subprocess
import time
import urllib.request
from pathlib import Path

import httpx

BASE_URL = "http://127.0.0.1:18001"
MODEL = "mlx-community/Qwen3-0.6B-4bit"
PYTHONPATH = (
    "/Users/xapqrt/.gemini/antigravity/scratch/vllm-metal-overlay:"
    "/Users/xapqrt/.gemini/antigravity/scratch/mlx-batch-invariant/python"
)

ROUNDS = 3
DECODE_TOKENS = 32
CONC = 4


def assert_no_servers_running() -> None:
    res = subprocess.run(
        ["pgrep", "-fl", "llama-server|vllm"],
        capture_output=True,
        text=True,
    )
    if res.returncode == 0 and res.stdout.strip():
        raise RuntimeError(f"Found lingering server processes:\n{res.stdout}")


def wait_for_server(proc: subprocess.Popen[bytes], timeout_s: float = 180.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            out = proc.stdout.read().decode("utf-8", errors="replace") if proc.stdout else ""
            raise RuntimeError(f"vllm serve exited prematurely ({proc.returncode}):\n{out[-2000:]}")
        try:
            with urllib.request.urlopen(f"{BASE_URL}/health", timeout=2.0) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("Server did not become healthy in time")


def start_server(vllm_inv: str) -> subprocess.Popen[bytes]:
    assert_no_servers_running()
    env = {
        **os.environ,
        "PYTHONPATH": PYTHONPATH,
        "MLX_BATCH_INVARIANT": "1",
        "VLLM_BATCH_INVARIANT": vllm_inv,
    }
    cmd = [
        "/opt/homebrew/bin/vllm",
        "serve",
        MODEL,
        "--port",
        "18001",
        "--gpu-memory-utilization",
        "0.35",
        "--max-model-len",
        "1024",
        "--block-size",
        "16",
        "--max-num-seqs",
        "8",
        "--max-num-batched-tokens",
        "128",
        "--enable-prefix-caching",
    ]
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        wait_for_server(proc)
    except Exception:
        stop_server(proc)
        raise
    return proc


def stop_server(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    if proc.stdout:
        proc.stdout.close()
    for _ in range(10):
        res = subprocess.run(["pgrep", "-fl", "llama-server|vllm"], capture_output=True, text=True)
        if res.returncode != 0 or not res.stdout.strip():
            return
        time.sleep(0.5)
    assert_no_servers_running()


def build_prompt(approx_tokens: int, salt: str) -> str:
    unit = f"Explain signal processing theorem {salt} and Fourier analysis in clear steps. "
    # Roughly ~14 tokens per unit; use 4 chars/token heuristic + exact tokenization check not required,
    # we also record actual prompt_tokens from usage.
    reps = max(1, approx_tokens // 14)
    return (unit * reps).strip()


async def send_one(client: httpx.AsyncClient, prompt: str, max_tokens: int) -> dict:
    t0 = time.perf_counter()
    resp = await client.post(
        f"{BASE_URL}/v1/completions",
        json={
            "model": MODEL,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.0,
        },
        timeout=120.0,
    )
    resp.raise_for_status()
    dt = time.perf_counter() - t0
    data = resp.json()
    usage = data.get("usage", {})
    return {
        "latency_s": dt,
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
    }


async def run_batch(prompts: list[str], max_tokens: int) -> dict:
    async with httpx.AsyncClient() as client:
        t0 = time.perf_counter()
        results = await asyncio.gather(*(send_one(client, p, max_tokens) for p in prompts))
        wall_s = time.perf_counter() - t0
    total_prompt = sum(r["prompt_tokens"] for r in results)
    total_comp = sum(r["completion_tokens"] for r in results)
    mean_lat = statistics.mean(r["latency_s"] for r in results)
    return {
        "wall_s": wall_s,
        "agg_decode_tps": total_comp / wall_s if wall_s > 0 else 0.0,
        "mean_req_latency_s": mean_lat,
        "total_prompt_tokens": total_prompt,
        "total_completion_tokens": total_comp,
    }


def benchmark_config(vllm_inv: str) -> dict:
    proc = start_server(vllm_inv)
    try:
        # Warmup (excluded)
        warm_prompts = [build_prompt(64, f"warm_{i}") for i in range(CONC)]
        asyncio.run(run_batch(warm_prompts, DECODE_TOKENS))

        workloads = {
            "mixed_prefill_decode_L64": {"approx_L": 64},
            "long_ctx_decode_L560": {"approx_L": 560},
        }
        out = {}
        for wk_name, spec in workloads.items():
            # 1 warmup per workload
            w_prompts = [build_prompt(spec["approx_L"], f"{wk_name}_w_{i}") for i in range(CONC)]
            asyncio.run(run_batch(w_prompts, DECODE_TOKENS))

            rounds_data = []
            for r in range(ROUNDS):
                prompts = [
                    build_prompt(spec["approx_L"], f"{wk_name}_r{r}_c{i}_{vllm_inv}")
                    for i in range(CONC)
                ]
                res = asyncio.run(run_batch(prompts, DECODE_TOKENS))
                rounds_data.append(res)
            wall_vals = [x["wall_s"] for x in rounds_data]
            tps_vals = [x["agg_decode_tps"] for x in rounds_data]
            out[wk_name] = {
                "rounds": rounds_data,
                "median_wall_s": statistics.median(wall_vals),
                "median_agg_decode_tps": statistics.median(tps_vals),
                "mean_prompt_tokens_per_req": statistics.mean(
                    x["total_prompt_tokens"] / CONC for x in rounds_data
                ),
            }
        return out
    finally:
        stop_server(proc)


def main() -> None:
    assert_no_servers_running()
    art_dir = Path(__file__).resolve().parent

    print("[P2B] Benchmarking VLLM_BATCH_INVARIANT=0 (MLX_BATCH_INVARIANT=1)...", flush=True)
    res_0 = benchmark_config("0")
    time.sleep(5)
    print("[P2B] Benchmarking VLLM_BATCH_INVARIANT=1 (MLX_BATCH_INVARIANT=1)...", flush=True)
    res_1 = benchmark_config("1")
    assert_no_servers_running()

    comparison = {}
    for wk in ["mixed_prefill_decode_L64", "long_ctx_decode_L560"]:
        w0 = res_0[wk]["median_wall_s"]
        w1 = res_1[wk]["median_wall_s"]
        t0 = res_0[wk]["median_agg_decode_tps"]
        t1 = res_1[wk]["median_agg_decode_tps"]
        comparison[wk] = {
            "vllm_inv_0_wall_s": w0,
            "vllm_inv_1_wall_s": w1,
            "wall_overhead_pct": (w1 - w0) / w0 * 100.0,
            "vllm_inv_0_tps": t0,
            "vllm_inv_1_tps": t1,
            "tps_delta_pct": (t1 - t0) / t0 * 100.0,
        }

    payload = {
        "model": MODEL,
        "conc": CONC,
        "decode_tokens": DECODE_TOKENS,
        "rounds": ROUNDS,
        "configs": {
            "vllm_inv_0": res_0,
            "vllm_inv_1": res_1,
        },
        "comparison": comparison,
    }
    out_path = art_dir / "bench_vllm_overlay.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"Wrote {out_path}", flush=True)
    for wk, row in comparison.items():
        print(
            f"  {wk}: wall {row['vllm_inv_0_wall_s']:.3f}s -> {row['vllm_inv_1_wall_s']:.3f}s "
            f"({row['wall_overhead_pct']:+.2f}%), tps {row['vllm_inv_0_tps']:.2f} -> {row['vllm_inv_1_tps']:.2f} "
            f"({row['tps_delta_pct']:+.2f}%)",
            flush=True,
        )


if __name__ == "__main__":
    main()
