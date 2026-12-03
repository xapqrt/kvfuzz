#!/usr/bin/env python3
"""M2 Exit Gate: Before/After Same-Build (JIT_0 vs JIT_1) + AOT_0 Comparison + Prefill TTFT."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

MODEL_ID = "mlx-community/Qwen3-0.6B-4bit"
PREFILL_LENS = [16, 64, 128, 169, 512, 2048]
DECODE_GEN_TOKENS = 128
BATCH_SIZES = [4, 8, 16, 32]
WARMUP = 2
ITERS = 5

VLLM_PY = "/opt/homebrew/Cellar/vllm-metal/0.34.0/libexec/bin/python3.12"
LOCAL_PYTHONPATH = "/Users/xapqrt/.gemini/antigravity/scratch/mlx-batch-invariant/python"


def run_worker(config_name: str, out_path: str) -> None:
    import mlx.core as mx
    import mlx_lm
    from mlx_lm.sample_utils import make_sampler

    model, tokenizer = mlx_lm.load(MODEL_ID)
    sampler = make_sampler(temp=0.0)

    base_text = (
        "Explain the mathematics of Fourier transforms, Laplace transforms, "
        "and discrete-time signal processing in thorough detail, including "
        "convergence, convolution theorems, Parseval's identity, windowing, "
        "and fast algorithms. "
    ) * 120
    base_tokens = tokenizer.encode(base_text, add_special_tokens=False)
    if len(base_tokens) < 2048:
        base_tokens = base_tokens * ((2048 // len(base_tokens)) + 2)

    prefill = {}
    for L in PREFILL_LENS:
        prompt = base_tokens[:L]
        for _ in range(WARMUP):
            for _ in mlx_lm.stream_generate(model, tokenizer, prompt, max_tokens=1, sampler=sampler):
                pass
            mx.synchronize()
        ttft_ms = []
        ptps = []
        for _ in range(ITERS):
            mx.synchronize()
            t0 = time.perf_counter()
            last_resp = None
            for r in mlx_lm.stream_generate(model, tokenizer, prompt, max_tokens=1, sampler=sampler):
                last_resp = r
            mx.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            assert last_resp is not None
            ttft_ms.append(dt_ms)
            ptps.append(float(last_resp.prompt_tps))
        prefill[str(L)] = {
            "median_ttft_ms": statistics.median(ttft_ms),
            "median_prompt_tps": statistics.median(ptps),
        }

    decode_prompt = base_tokens[:32]
    for _ in range(WARMUP):
        for _ in mlx_lm.stream_generate(model, tokenizer, decode_prompt, max_tokens=DECODE_GEN_TOKENS, sampler=sampler):
            pass
        mx.synchronize()

    m1_tps = []
    m1_ms = []
    for _ in range(ITERS):
        mx.synchronize()
        last_resp = None
        for r in mlx_lm.stream_generate(model, tokenizer, decode_prompt, max_tokens=DECODE_GEN_TOKENS, sampler=sampler):
            last_resp = r
        mx.synchronize()
        assert last_resp is not None
        m1_tps.append(float(last_resp.generation_tps))
        m1_ms.append((last_resp.generation_tokens / float(last_resp.generation_tps)) * 1000.0)

    batched = {}
    for B in BATCH_SIZES:
        prompts = [base_tokens[i * 8 : i * 8 + 32] for i in range(B)]
        for _ in range(WARMUP):
            mlx_lm.batch_generate(model, tokenizer, prompts, max_tokens=DECODE_GEN_TOKENS, sampler=sampler, verbose=False)
            mx.synchronize()
        agg_tps = []
        dec_ms = []
        for _ in range(ITERS):
            mx.synchronize()
            bres = mlx_lm.batch_generate(model, tokenizer, prompts, max_tokens=DECODE_GEN_TOKENS, sampler=sampler, verbose=False)
            mx.synchronize()
            st = bres.stats
            agg_tps.append(float(st.generation_tokens) / float(st.decode_time))
            dec_ms.append(float(st.decode_time) * 1000.0)
        batched[str(B)] = {
            "median_tps": statistics.median(agg_tps),
            "median_decode_ms": statistics.median(dec_ms),
        }

    payload = {
        "config": config_name,
        "mlx_core_file": mx.__file__,
        "mlx_batch_invariant": os.environ.get("MLX_BATCH_INVARIANT", "unset"),
        "prefill": prefill,
        "M1": {
            "median_tps": statistics.median(m1_tps),
            "median_decode_ms": statistics.median(m1_ms),
            "ms_per_tok": statistics.median(m1_ms) / DECODE_GEN_TOKENS,
        },
        "batched": batched,
    }
    Path(out_path).write_text(json.dumps(payload, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--config", default="")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    if args.worker:
        run_worker(args.config, args.out)
        return

    art_dir = Path(__file__).resolve().parent
    c0_path = art_dir / "profile_m2_c0.json"
    c0 = json.loads(c0_path.read_text()) if c0_path.exists() else {}

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        configs = [
            ("aot_0", None, "0"),
            ("jit_0", LOCAL_PYTHONPATH, "0"),
            ("jit_1", LOCAL_PYTHONPATH, "1"),
        ]
        results = {}
        for name, py_path, inv_val in configs:
            env = os.environ.copy()
            env["MLX_BATCH_INVARIANT"] = inv_val
            if py_path:
                env["PYTHONPATH"] = py_path
            else:
                env.pop("PYTHONPATH", None)
            out_f = tmp / f"{name}.json"
            print(f"[exit-gate] Running {name}...", flush=True)
            subprocess.run([VLLM_PY, __file__, "--worker", "--config", name, "--out", str(out_f)], env=env, check=True)
            results[name] = json.loads(out_f.read_text())

    comparison = {"decode": {}, "prefill": {}}
    for k in ["M1"] + [str(b) for b in BATCH_SIZES]:
        def get_tps(d, cfg):
            return d[cfg]["M1"]["median_tps"] if k == "M1" else d[cfg]["batched"][k]["median_tps"]
        a0 = get_tps(results, "aot_0")
        j0 = get_tps(results, "jit_0")
        j1 = get_tps(results, "jit_1")
        j1_c0 = get_tps(c0["e2e"], "jit_1") if "e2e" in c0 else None
        comparison["decode"][k] = {
            "aot_0_tps": a0,
            "jit_0_tps": j0,
            "jit_1_before_c0_tps": j1_c0,
            "jit_1_after_tps": j1,
            "same_build_lat_overhead_pct": (j0 - j1) / j1 * 100.0,
            "vs_aot_lat_overhead_pct": (a0 - j1) / j1 * 100.0,
            "speedup_vs_c0_pct": ((j1 - j1_c0) / j1_c0 * 100.0) if j1_c0 else None,
        }
    for L in [str(x) for x in PREFILL_LENS]:
        a0 = results["aot_0"]["prefill"][L]["median_ttft_ms"]
        j0 = results["jit_0"]["prefill"][L]["median_ttft_ms"]
        j1 = results["jit_1"]["prefill"][L]["median_ttft_ms"]
        comparison["prefill"][L] = {
            "aot_0_ttft_ms": a0,
            "jit_0_ttft_ms": j0,
            "jit_1_ttft_ms": j1,
            "same_build_overhead_pct": (j1 - j0) / j0 * 100.0,
            "vs_aot_overhead_pct": (j1 - a0) / a0 * 100.0,
        }

    out_json = art_dir / "bench_overhead_v2.json"
    out_json.write_text(json.dumps({"configs": results, "comparison": comparison}, indent=2))
    print(f"Wrote {out_json}")
    print("\n=== M2 Exit Gate: Decode (tok/s) ===")
    for k, row in comparison["decode"].items():
        print(
            f"  {k:>3}: AOT_0={row['aot_0_tps']:7.2f}  JIT_0={row['jit_0_tps']:7.2f}  "
            f"JIT_1(c0)={row['jit_1_before_c0_tps']:7.2f} -> JIT_1(kept)={row['jit_1_after_tps']:7.2f} | "
            f"same-build={row['same_build_lat_overhead_pct']:+6.2f}%  vs-AOT={row['vs_aot_lat_overhead_pct']:+6.2f}%  "
            f"speedup={row['speedup_vs_c0_pct']:+5.2f}%"
        )
    print("\n=== M2 Exit Gate: Prefill TTFT (ms) ===")
    for L, row in comparison["prefill"].items():
        print(
            f"  L={L:>4}: AOT_0={row['aot_0_ttft_ms']:6.2f}ms  JIT_0={row['jit_0_ttft_ms']:6.2f}ms  "
            f"JIT_1={row['jit_1_ttft_ms']:6.2f}ms | same-build={row['same_build_overhead_pct']:+6.2f}%  vs-AOT={row['vs_aot_overhead_pct']:+6.2f}%"
        )


if __name__ == "__main__":
    main()
