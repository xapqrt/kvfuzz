#!/usr/bin/env python3
"""Cycle 0: 3-Config Benchmark (AOT_0, JIT_0, JIT_1) + Per-Op M=1 Decode Profiler."""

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

MODEL_ID = "mlx-community/Qwen3-0.6B-4bit"
DECODE_GEN_TOKENS = 128
BATCH_SIZES = [4, 8, 16, 32]
E2E_WARMUP = 2
E2E_ITERS = 5

VLLM_PY = "/opt/homebrew/Cellar/vllm-metal/0.34.0/libexec/bin/python3.12"
LOCAL_PYTHONPATH = "/Users/xapqrt/.gemini/antigravity/scratch/mlx-batch-invariant/python"


def run_e2e_worker(config_name: str, out_path: str) -> None:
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

    decode_prompt = base_tokens[:32]
    for _ in range(E2E_WARMUP):
        for _ in mlx_lm.stream_generate(model, tokenizer, decode_prompt, max_tokens=DECODE_GEN_TOKENS, sampler=sampler):
            pass
        mx.synchronize()

    m1_tps = []
    m1_ms = []
    for _ in range(E2E_ITERS):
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
        for _ in range(E2E_WARMUP):
            mlx_lm.batch_generate(model, tokenizer, prompts, max_tokens=DECODE_GEN_TOKENS, sampler=sampler, verbose=False)
            mx.synchronize()

        agg_tps = []
        dec_ms = []
        for _ in range(E2E_ITERS):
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
        "M1": {
            "median_tps": statistics.median(m1_tps),
            "median_decode_ms": statistics.median(m1_ms),
            "ms_per_tok": statistics.median(m1_ms) / DECODE_GEN_TOKENS,
        },
        "batched": batched,
    }
    Path(out_path).write_text(json.dumps(payload, indent=2))


def run_profile_worker(config_name: str, out_path: str) -> None:
    import mlx.core as mx
    import mlx.nn as nn
    import mlx_lm
    from mlx_lm.models.base import scaled_dot_product_attention
    from mlx_lm.models.cache import make_prompt_cache

    model, tokenizer = mlx_lm.load(MODEL_ID)
    inner = model.model  # Qwen3Model
    layers = inner.layers

    # Prefill 32 tokens to populate KV cache
    prompt = mx.array([[100 + i for i in range(32)]], dtype=mx.int32)
    cache = make_prompt_cache(model)
    logits = model(prompt, cache=cache)
    mx.eval(logits)
    mx.synchronize()

    tok = mx.array([[42]], dtype=mx.int32)
    mx.eval(tok)

    OP_CATS = ["rms_norm", "qkv_proj", "rope", "sdpa", "o_proj", "mlp_gate_up", "mlp_down", "lm_head"]
    all_runs: dict[str, list[float]] = {k: [] for k in OP_CATS}
    all_runs["total_unsplit"] = []

    def timed_step(record: bool) -> None:
        # 1. Unsplit full step
        # Use a temporary shallow copy of cache offsets? No, just advance cache or reset offset=32
        for c in cache:
            c.offset = 32
        mx.synchronize()
        t_start = time.perf_counter()
        out_unsplit = model(tok, cache=cache)
        mx.eval(out_unsplit)
        mx.synchronize()
        if record:
            all_runs["total_unsplit"].append((time.perf_counter() - t_start) * 1000.0)

        # 2. Per-op split step across 28 layers
        for c in cache:
            c.offset = 32
        totals = {k: 0.0 for k in OP_CATS}

        h = inner.embed_tokens(tok)
        mx.eval(h)
        mx.synchronize()

        for layer, c in zip(layers, cache):
            attn = layer.self_attn

            # input_layernorm
            t0 = time.perf_counter()
            x_norm = layer.input_layernorm(h)
            mx.eval(x_norm)
            mx.synchronize()
            totals["rms_norm"] += time.perf_counter() - t0

            # qkv_proj
            t0 = time.perf_counter()
            q = attn.q_proj(x_norm)
            k = attn.k_proj(x_norm)
            v = attn.v_proj(x_norm)
            mx.eval(q, k, v)
            mx.synchronize()
            totals["qkv_proj"] += time.perf_counter() - t0

            # q_norm, k_norm
            t0 = time.perf_counter()
            q = attn.q_norm(q.reshape(1, 1, attn.n_heads, -1)).transpose(0, 2, 1, 3)
            k = attn.k_norm(k.reshape(1, 1, attn.n_kv_heads, -1)).transpose(0, 2, 1, 3)
            v = v.reshape(1, 1, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
            mx.eval(q, k, v)
            mx.synchronize()
            totals["rms_norm"] += time.perf_counter() - t0

            # rope
            t0 = time.perf_counter()
            q = attn.rope(q, offset=c.offset)
            k = attn.rope(k, offset=c.offset)
            mx.eval(q, k)
            mx.synchronize()
            totals["rope"] += time.perf_counter() - t0

            # sdpa (+ cache update)
            t0 = time.perf_counter()
            k, v = c.update_and_fetch(k, v)
            attn_out = scaled_dot_product_attention(q, k, v, cache=c, scale=attn.scale, mask=None)
            attn_out = attn_out.transpose(0, 2, 1, 3).reshape(1, 1, -1)
            mx.eval(attn_out)
            mx.synchronize()
            totals["sdpa"] += time.perf_counter() - t0

            # o_proj
            t0 = time.perf_counter()
            r = attn.o_proj(attn_out)
            mx.eval(r)
            mx.synchronize()
            totals["o_proj"] += time.perf_counter() - t0

            h = h + r
            mx.eval(h)
            mx.synchronize()

            # post_attention_layernorm
            t0 = time.perf_counter()
            h_norm = layer.post_attention_layernorm(h)
            mx.eval(h_norm)
            mx.synchronize()
            totals["rms_norm"] += time.perf_counter() - t0

            # mlp_gate_up
            t0 = time.perf_counter()
            g = layer.mlp.gate_proj(h_norm)
            u = layer.mlp.up_proj(h_norm)
            act = layer.mlp.act_fn(g) * u if hasattr(layer.mlp, "act_fn") else nn.silu(g) * u
            mx.eval(act)
            mx.synchronize()
            totals["mlp_gate_up"] += time.perf_counter() - t0

            # mlp_down
            t0 = time.perf_counter()
            m_out = layer.mlp.down_proj(act)
            mx.eval(m_out)
            mx.synchronize()
            totals["mlp_down"] += time.perf_counter() - t0

            h = h + m_out
            mx.eval(h)
            mx.synchronize()

        # final norm
        t0 = time.perf_counter()
        h = inner.norm(h)
        mx.eval(h)
        mx.synchronize()
        totals["rms_norm"] += time.perf_counter() - t0

        # lm_head
        t0 = time.perf_counter()
        if model.args.tie_word_embeddings:
            logits_out = inner.embed_tokens.as_linear(h)
        else:
            logits_out = model.lm_head(h)
        mx.eval(logits_out)
        mx.synchronize()
        totals["lm_head"] += time.perf_counter() - t0

        if record:
            for k in OP_CATS:
                all_runs[k].append(totals[k] * 1000.0)

    for _ in range(5):
        timed_step(record=False)
    for _ in range(20):
        timed_step(record=True)

    summary = {k: statistics.median(v) for k, v in all_runs.items()}
    summary["sum_ops_ms"] = sum(summary[k] for k in OP_CATS)
    Path(out_path).write_text(json.dumps({"config": config_name, "profile_ms": summary}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=["e2e", "profile"], default=None)
    parser.add_argument("--config", default="")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    if args.worker == "e2e":
        run_e2e_worker(args.config, args.out)
        return
    if args.worker == "profile":
        run_profile_worker(args.config, args.out)
        return

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        configs = [
            ("aot_0", None, "0"),
            ("jit_0", LOCAL_PYTHONPATH, "0"),
            ("jit_1", LOCAL_PYTHONPATH, "1"),
        ]
        e2e_results = {}
        for name, py_path, inv_val in configs:
            env = os.environ.copy()
            env["MLX_BATCH_INVARIANT"] = inv_val
            if py_path:
                env["PYTHONPATH"] = py_path
            else:
                env.pop("PYTHONPATH", None)
            out_f = tmp / f"e2e_{name}.json"
            print(f"[c0] Running e2e {name}...", flush=True)
            subprocess.run([VLLM_PY, __file__, "--worker", "e2e", "--config", name, "--out", str(out_f)], env=env, check=True)
            e2e_results[name] = json.loads(out_f.read_text())

        prof_results = {}
        for name, py_path, inv_val in [("jit_0", LOCAL_PYTHONPATH, "0"), ("jit_1", LOCAL_PYTHONPATH, "1")]:
            env = os.environ.copy()
            env["MLX_BATCH_INVARIANT"] = inv_val
            env["PYTHONPATH"] = py_path
            out_f = tmp / f"prof_{name}.json"
            print(f"[c0] Running per-op profile {name}...", flush=True)
            subprocess.run([VLLM_PY, __file__, "--worker", "profile", "--config", name, "--out", str(out_f)], env=env, check=True)
            prof_results[name] = json.loads(out_f.read_text())

    out_json = Path(__file__).resolve().parent / "profile_m2_c0.json"
    combined = {"e2e": e2e_results, "profile": prof_results}
    out_json.write_text(json.dumps(combined, indent=2))

    print("\n=== E2E Decode (tok/s) ===")
    for key in ["M1"] + [str(b) for b in BATCH_SIZES]:
        def get_tps(cfg):
            return e2e_results[cfg]["M1"]["median_tps"] if key == "M1" else e2e_results[cfg]["batched"][key]["median_tps"]
        a0, j0, j1 = get_tps("aot_0"), get_tps("jit_0"), get_tps("jit_1")
        ov_aot = (a0 - j1) / j1 * 100.0  # latency overhead: (1/j1 - 1/a0)/(1/a0) = a0/j1 - 1
        ov_jit = (j0 - j1) / j1 * 100.0
        print(f"  {key:>3}: AOT_0={a0:7.2f}  JIT_0={j0:7.2f}  JIT_1={j1:7.2f}  | same-build lat overhead={ov_jit:+6.2f}%  vs-AOT lat overhead={ov_aot:+6.2f}%")

    print("\n=== Per-Op M=1 Decode Profile (ms/tok across 28 layers) ===")
    p0 = prof_results["jit_0"]["profile_ms"]
    p1 = prof_results["jit_1"]["profile_ms"]
    for k in ["qkv_proj", "o_proj", "mlp_gate_up", "mlp_down", "sdpa", "rms_norm", "rope", "lm_head", "sum_ops_ms", "total_unsplit"]:
        d_ms = p1[k] - p0[k]
        pct = (d_ms / p0[k] * 100.0) if p0[k] else 0.0
        print(f"  {k:<14}: JIT_0={p0[k]:6.3f}ms  JIT_1={p1[k]:6.3f}ms  delta={d_ms:+6.3f}ms ({pct:+6.2f}%)")


if __name__ == "__main__":
    main()
