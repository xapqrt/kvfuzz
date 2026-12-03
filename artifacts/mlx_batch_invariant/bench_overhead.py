#!/usr/bin/env python3
"""Overhead benchmark: Stock (MLX_BATCH_INVARIANT=0) vs Patched (MLX_BATCH_INVARIANT=1).

Runs stock and patched modes in separate Python subprocesses because
mlx's batch_invariant_enabled() caches the env var on first call per process.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path


QUANT_SHAPES = [
    ("q_proj", 1024, 2048),
    ("mlp_up", 1024, 3072),
    ("mlp_down", 3072, 1024),
]
QUANT_MS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 2048]

LM_HEAD_SHAPE = ("lm_head", 1024, 151936)
LM_HEAD_MS = [1, 4, 16, 64, 128, 512]

PREFILL_LENS = [16, 64, 128, 169, 512, 2048]
DECODE_GEN_TOKENS = 128
BATCH_SIZES = [4, 8]
MODEL_ID = "mlx-community/Qwen3-0.6B-4bit"

MICRO_WARMUP = 10
MICRO_ITERS = 40
E2E_WARMUP = 2
E2E_ITERS = 10


def percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    idx = (len(sorted_vals) - 1) * (p / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def summarize_ms(times_s: list[float]) -> dict[str, float]:
    ms = sorted(t * 1000.0 for t in times_s)
    return {
        "median_ms": statistics.median(ms),
        "p90_ms": percentile(ms, 90.0),
        "min_ms": ms[0],
        "max_ms": ms[-1],
        "iters": len(ms),
    }


def summarize_tps(tps_vals: list[float]) -> dict[str, float]:
    s = sorted(tps_vals)
    return {
        "median_tps": statistics.median(s),
        "p90_tps": percentile(s, 90.0),
        "min_tps": s[0],
        "max_tps": s[-1],
        "iters": len(s),
    }


def run_worker(mode: str, out_path: str) -> None:
    import mlx.core as mx
    import mlx_lm
    from mlx_lm.sample_utils import make_sampler

    env_val = os.environ.get("MLX_BATCH_INVARIANT", "")
    expected = "1" if mode == "patched" else "0"
    if env_val != expected:
        raise RuntimeError(f"Expected MLX_BATCH_INVARIANT={expected}, got {env_val!r}")

    mx.random.seed(42)

    # 1. Microbenchmark: mx.quantized_matmul (bits=4, group_size=64, bfloat16)
    quant_results: dict[str, dict[str, dict]] = {}
    for name, K, N in QUANT_SHAPES:
        quant_results[name] = {}
        w_fp = mx.random.normal((N, K), dtype=mx.bfloat16)
        w_q, scales, biases = mx.quantize(w_fp, group_size=64, bits=4)
        mx.eval(w_q, scales, biases)
        mx.synchronize()

        for M in QUANT_MS:
            x = mx.random.normal((M, K), dtype=mx.bfloat16)
            mx.eval(x)
            mx.synchronize()

            for _ in range(MICRO_WARMUP):
                y = mx.quantized_matmul(
                    x, w_q, scales=scales, biases=biases,
                    transpose=True, group_size=64, bits=4,
                )
                mx.eval(y)
            mx.synchronize()

            times_s: list[float] = []
            for _ in range(MICRO_ITERS):
                mx.synchronize()
                t0 = time.perf_counter()
                y = mx.quantized_matmul(
                    x, w_q, scales=scales, biases=biases,
                    transpose=True, group_size=64, bits=4,
                )
                mx.eval(y)
                mx.synchronize()
                times_s.append(time.perf_counter() - t0)

            stats = summarize_ms(times_s)
            med_s = stats["median_ms"] / 1000.0
            flops = 2.0 * M * K * N
            # Bytes: x (bf16) + w_q (4-bit) + scales (bf16) + biases (bf16) + y (bf16)
            bytes_moved = (
                M * K * 2.0
                + N * K * 0.5
                + (N * K / 64.0) * 2.0 * 2.0
                + M * N * 2.0
            )
            stats["tflops"] = flops / (med_s * 1e12)
            stats["bandwidth_gbs"] = bytes_moved / (med_s * 1e9)
            stats["K"] = K
            stats["N"] = N
            quant_results[name][str(M)] = stats

    # 2. Microbenchmark: Dense mx.matmul (bfloat16, lm_head D=1024 -> V=151936)
    _, D, V = LM_HEAD_SHAPE
    w_dense = mx.random.normal((D, V), dtype=mx.bfloat16)
    mx.eval(w_dense)
    mx.synchronize()

    lm_head_results: dict[str, dict] = {}
    for M in LM_HEAD_MS:
        x = mx.random.normal((M, D), dtype=mx.bfloat16)
        mx.eval(x)
        mx.synchronize()

        for _ in range(MICRO_WARMUP):
            y = mx.matmul(x, w_dense)
            mx.eval(y)
        mx.synchronize()

        times_s = []
        for _ in range(MICRO_ITERS):
            mx.synchronize()
            t0 = time.perf_counter()
            y = mx.matmul(x, w_dense)
            mx.eval(y)
            mx.synchronize()
            times_s.append(time.perf_counter() - t0)

        stats = summarize_ms(times_s)
        med_s = stats["median_ms"] / 1000.0
        flops = 2.0 * M * D * V
        bytes_moved = (M * D + D * V + M * V) * 2.0
        stats["tflops"] = flops / (med_s * 1e12)
        stats["bandwidth_gbs"] = bytes_moved / (med_s * 1e9)
        stats["D"] = D
        stats["V"] = V
        lm_head_results[str(M)] = stats

    # Free microbenchmark tensors before loading model
    del w_dense, w_fp, w_q, scales, biases, x, y
    mx.clear_cache()

    # 3. End-to-End LLM Benchmark (mlx_lm on mlx-community/Qwen3-0.6B-4bit)
    model, tokenizer = mlx_lm.load(MODEL_ID)
    sampler = make_sampler(temp=0.0)

    base_text = (
        "Explain the mathematics of Fourier transforms, Laplace transforms, "
        "and discrete-time signal processing in thorough detail, including "
        "convergence, convolution theorems, Parseval's identity, windowing, "
        "and fast algorithms. "
    ) * 120
    base_tokens: list[int] = tokenizer.encode(base_text, add_special_tokens=False)
    if len(base_tokens) < 2048:
        base_tokens = (base_tokens * ((2048 // len(base_tokens)) + 2))

    # 3a. Prefill TTFT
    prefill_results: dict[str, dict] = {}
    for plen in PREFILL_LENS:
        prompt_ids = base_tokens[:plen]

        for _ in range(E2E_WARMUP):
            mx.synchronize()
            next(mlx_lm.stream_generate(model, tokenizer, prompt_ids, max_tokens=1, sampler=sampler))
            mx.synchronize()

        times_s = []
        prompt_tps_vals = []
        for _ in range(E2E_ITERS):
            mx.synchronize()
            t0 = time.perf_counter()
            resp = next(mlx_lm.stream_generate(model, tokenizer, prompt_ids, max_tokens=1, sampler=sampler))
            mx.synchronize()
            dt = time.perf_counter() - t0
            times_s.append(dt)
            prompt_tps_vals.append(plen / dt)

        ms_stats = summarize_ms(times_s)
        tps_stats = summarize_tps(prompt_tps_vals)
        prefill_results[str(plen)] = {
            **ms_stats,
            **tps_stats,
            "prompt_tokens": plen,
        }

    # 3b. Single-Stream Decode (M=1, 128 generated tokens)
    decode_prompt = base_tokens[:32]
    for _ in range(E2E_WARMUP):
        for r in mlx_lm.stream_generate(model, tokenizer, decode_prompt, max_tokens=DECODE_GEN_TOKENS, sampler=sampler):
            pass
        mx.synchronize()

    m1_tps_vals: list[float] = []
    m1_decode_ms: list[float] = []
    m1_gen_counts: list[int] = []
    for _ in range(E2E_ITERS):
        mx.synchronize()
        last_resp = None
        for r in mlx_lm.stream_generate(model, tokenizer, decode_prompt, max_tokens=DECODE_GEN_TOKENS, sampler=sampler):
            last_resp = r
        mx.synchronize()
        assert last_resp is not None
        m1_tps_vals.append(float(last_resp.generation_tps))
        m1_decode_ms.append((last_resp.generation_tokens / float(last_resp.generation_tps)) * 1000.0)
        m1_gen_counts.append(int(last_resp.generation_tokens))

    m1_decode_results = {
        **summarize_tps(m1_tps_vals),
        "median_decode_ms": statistics.median(sorted(m1_decode_ms)),
        "p90_decode_ms": percentile(sorted(m1_decode_ms), 90.0),
        "gen_tokens_min": min(m1_gen_counts),
        "gen_tokens_max": max(m1_gen_counts),
    }

    # 3c. Batched Decode (B=4 and B=8, 128 generated tokens)
    batched_results: dict[str, dict] = {}
    for B in BATCH_SIZES:
        prompts = [base_tokens[i * 8 : i * 8 + 32] for i in range(B)]
        for _ in range(E2E_WARMUP):
            mlx_lm.batch_generate(
                model, tokenizer, prompts, max_tokens=DECODE_GEN_TOKENS,
                sampler=sampler, verbose=False,
            )
            mx.synchronize()

        agg_tps_vals: list[float] = []
        decode_ms_vals: list[float] = []
        wall_ms_vals: list[float] = []
        gen_toks_vals: list[int] = []
        for _ in range(E2E_ITERS):
            mx.synchronize()
            bres = mlx_lm.batch_generate(
                model, tokenizer, prompts, max_tokens=DECODE_GEN_TOKENS,
                sampler=sampler, verbose=False,
            )
            mx.synchronize()
            st = bres.stats
            agg_tps_vals.append(float(st.generation_tokens) / float(st.decode_time))
            decode_ms_vals.append(float(st.decode_time) * 1000.0)
            wall_ms_vals.append(float(st.wall_time) * 1000.0)
            gen_toks_vals.append(int(st.generation_tokens))

        batched_results[str(B)] = {
            **summarize_tps(agg_tps_vals),
            "median_decode_ms": statistics.median(sorted(decode_ms_vals)),
            "p90_decode_ms": percentile(sorted(decode_ms_vals), 90.0),
            "median_wall_ms": statistics.median(sorted(wall_ms_vals)),
            "gen_tokens_min": min(gen_toks_vals),
            "gen_tokens_max": max(gen_toks_vals),
        }

    payload = {
        "mode": mode,
        "mlx_batch_invariant": env_val,
        "mlx_core_file": mx.__file__,
        "quantized_matmul": quant_results,
        "dense_matmul_lm_head": lm_head_results,
        "e2e_prefill_ttft": prefill_results,
        "e2e_decode_m1": m1_decode_results,
        "e2e_decode_batched": batched_results,
    }
    Path(out_path).write_text(json.dumps(payload, indent=2))


def pct_overhead(patched: float, stock: float) -> float:
    if stock == 0:
        return 0.0
    return ((patched - stock) / stock) * 100.0


def run_parent() -> None:
    out_json = Path(__file__).resolve().parent / "bench_overhead.json"
    with tempfile.TemporaryDirectory() as tmpdir:
        stock_file = Path(tmpdir) / "stock.json"
        patched_file = Path(tmpdir) / "patched.json"

        for mode, env_val, target in [
            ("stock", "0", stock_file),
            ("patched", "1", patched_file),
        ]:
            env = os.environ.copy()
            env["MLX_BATCH_INVARIANT"] = env_val
            print(f"[bench] Running {mode} subprocess (MLX_BATCH_INVARIANT={env_val})...", flush=True)
            subprocess.run(
                [sys.executable, __file__, "--worker", "--mode", mode, "--out", str(target)],
                env=env,
                check=True,
            )

        stock = json.loads(stock_file.read_text())
        patched = json.loads(patched_file.read_text())

    # Build combined report with % overhead
    combined = {
        "config": {
            "python": sys.executable,
            "mlx_core_file": stock["mlx_core_file"],
            "model_id": MODEL_ID,
            "micro_warmup": MICRO_WARMUP,
            "micro_iters": MICRO_ITERS,
            "e2e_warmup": E2E_WARMUP,
            "e2e_iters": E2E_ITERS,
            "decode_gen_tokens": DECODE_GEN_TOKENS,
        },
        "stock": stock,
        "patched": patched,
        "comparison": {
            "quantized_matmul": {},
            "dense_matmul_lm_head": {},
            "e2e_prefill_ttft": {},
            "e2e_decode_m1": {},
            "e2e_decode_batched": {},
        },
    }

    for name, _, _ in QUANT_SHAPES:
        combined["comparison"]["quantized_matmul"][name] = {}
        for M in QUANT_MS:
            k = str(M)
            s = stock["quantized_matmul"][name][k]
            p = patched["quantized_matmul"][name][k]
            combined["comparison"]["quantized_matmul"][name][k] = {
                "stock_median_ms": s["median_ms"],
                "patched_median_ms": p["median_ms"],
                "overhead_median_pct": pct_overhead(p["median_ms"], s["median_ms"]),
                "stock_p90_ms": s["p90_ms"],
                "patched_p90_ms": p["p90_ms"],
                "overhead_p90_pct": pct_overhead(p["p90_ms"], s["p90_ms"]),
                "stock_tflops": s["tflops"],
                "patched_tflops": p["tflops"],
                "stock_gb_s": s["bandwidth_gbs"],
                "patched_gb_s": p["bandwidth_gbs"],
            }

    for M in LM_HEAD_MS:
        k = str(M)
        s = stock["dense_matmul_lm_head"][k]
        p = patched["dense_matmul_lm_head"][k]
        combined["comparison"]["dense_matmul_lm_head"][k] = {
            "stock_median_ms": s["median_ms"],
            "patched_median_ms": p["median_ms"],
            "overhead_median_pct": pct_overhead(p["median_ms"], s["median_ms"]),
            "stock_p90_ms": s["p90_ms"],
            "patched_p90_ms": p["p90_ms"],
            "overhead_p90_pct": pct_overhead(p["p90_ms"], s["p90_ms"]),
            "stock_tflops": s["tflops"],
            "patched_tflops": p["tflops"],
            "stock_gb_s": s["bandwidth_gbs"],
            "patched_gb_s": p["bandwidth_gbs"],
        }

    for plen in PREFILL_LENS:
        k = str(plen)
        s = stock["e2e_prefill_ttft"][k]
        p = patched["e2e_prefill_ttft"][k]
        combined["comparison"]["e2e_prefill_ttft"][k] = {
            "stock_median_ms": s["median_ms"],
            "patched_median_ms": p["median_ms"],
            "overhead_ms_pct": pct_overhead(p["median_ms"], s["median_ms"]),
            "stock_p90_ms": s["p90_ms"],
            "patched_p90_ms": p["p90_ms"],
            "stock_median_tps": s["median_tps"],
            "patched_median_tps": p["median_tps"],
            "tps_change_pct": pct_overhead(p["median_tps"], s["median_tps"]),
        }

    s_m1 = stock["e2e_decode_m1"]
    p_m1 = patched["e2e_decode_m1"]
    combined["comparison"]["e2e_decode_m1"] = {
        "stock_median_tps": s_m1["median_tps"],
        "patched_median_tps": p_m1["median_tps"],
        "tps_change_pct": pct_overhead(p_m1["median_tps"], s_m1["median_tps"]),
        "stock_p90_tps": s_m1["p90_tps"],
        "patched_p90_tps": p_m1["p90_tps"],
        "stock_median_decode_ms": s_m1["median_decode_ms"],
        "patched_median_decode_ms": p_m1["median_decode_ms"],
        "latency_overhead_pct": pct_overhead(p_m1["median_decode_ms"], s_m1["median_decode_ms"]),
    }

    for B in BATCH_SIZES:
        k = str(B)
        s = stock["e2e_decode_batched"][k]
        p = patched["e2e_decode_batched"][k]
        combined["comparison"]["e2e_decode_batched"][k] = {
            "stock_median_tps": s["median_tps"],
            "patched_median_tps": p["median_tps"],
            "tps_change_pct": pct_overhead(p["median_tps"], s["median_tps"]),
            "stock_p90_tps": s["p90_tps"],
            "patched_p90_tps": p["p90_tps"],
            "stock_median_decode_ms": s["median_decode_ms"],
            "patched_median_decode_ms": p["median_decode_ms"],
            "latency_overhead_pct": pct_overhead(p["median_decode_ms"], s["median_decode_ms"]),
        }

    out_json.write_text(json.dumps(combined, indent=2))
    print(f"[bench] Saved {out_json}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--mode", choices=["stock", "patched"])
    parser.add_argument("--out", type=str)
    args = parser.parse_args()

    if args.worker:
        if not args.mode or not args.out:
            parser.error("--worker requires --mode and --out")
        run_worker(args.mode, args.out)
    else:
        run_parent()


if __name__ == "__main__":
    main()
