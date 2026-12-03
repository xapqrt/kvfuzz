#!/usr/bin/env python3
"""M3 Task 1: Float32 Accuracy Parity Test for Qwen3-0.6B-4bit."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

OUT_PATH = Path(
    "/Users/xapqrt/.gemini/antigravity/scratch/kvfuzz/artifacts/mlx_batch_invariant/accuracy_f32.json"
)
MODEL_ID = "mlx-community/Qwen3-0.6B-4bit"

OP_002_PROMPT = (
    "seedpfx000_527 seedpfx001_253 seedpfx002_193 seedpfx003_967 "
    "seedpfx004_975 seedpfx005_916 seedpfx006_650 seedpfx007_751 "
    "seedpfx008_603 seedpfx009_687 seedpfx010_962 seedpfx011_473 "
    "seedpfx012_093 seedpfx013_322 seedpfx014_811 seedpfx015_219 s2016_208"
)

DIVERSE_PROMPTS: dict[str, str] = {
    "code_python": (
        "Write a clean, well-documented Python implementation of a thread-safe LRU cache "
        "using collections.OrderedDict and threading.RLock. Include type annotations, "
        "get(key, default=None), put(key, value), delete(key), clear(), and a __len__ method. "
        "Also explain the time complexity of each operation and provide unit tests covering "
        "eviction order, updating existing keys, capacity edge cases such as capacity=1, "
        "and concurrent reads and writes from multiple worker threads. Make sure to handle "
        "re-entrant calls safely and discuss how Python's GIL interacts with RLock in "
        "CPU-bound vs I/O-bound workloads. Finally, compare this approach against "
        "functools.lru_cache for class methods and explain memory leak pitfalls when "
        "caching bound methods on short-lived instances."
    ),
    "math_proof": (
        "Prove carefully that there are infinitely many prime numbers congruent to 3 modulo 4, "
        "and then explain why the same elementary Euclidean argument does not directly work "
        "for primes congruent to 1 modulo 4 without using quadratic reciprocity. "
        "In the second part of your explanation, state the Law of Quadratic Reciprocity "
        "for odd primes p and q, show how (-1 | p) = (-1)^((p-1)/2) characterizes primes "
        "congruent to 1 mod 4, and use N = (2 * p_1 * p_2 * ... * p_k)^2 + 1 to complete "
        "the proof for 1 mod 4. Keep every step mathematically rigorous, explicitly checking "
        "why N is odd, why every prime divisor q of N satisfies q != 2 and (-1 | q) = 1, "
        "and why none of the p_i can divide N."
    ),
    "systems_os": (
        "Explain in detail how virtual memory paging, translation lookaside buffers (TLBs), "
        "and copy-on-write (CoW) fork() interact in modern 64-bit operating system kernels "
        "such as Linux and XNU. Walk through what happens at the hardware and kernel levels "
        "when a parent process calls fork(), both parent and child read from a shared page, "
        "and then the child writes to that page. Include the page table entry (PTE) flags "
        "involved (present, read/write, user/supervisor, dirty, accessed), how TLB shootdowns "
        "work across multiple CPU cores via inter-processor interrupts (IPIs), and why "
        "transparent huge pages (THP) can amplify CoW page-fault latency spikes in "
        "latency-sensitive in-memory databases like Redis."
    ),
    "json_schema": (
        "You are designing a strict JSON telemetry schema for a distributed inference engine "
        "running on Apple Silicon GPUs. Define a JSON object containing fields for request_id, "
        "timestamp_utc, model_id, quant_bits, group_size, prompt_tokens, generated_tokens, "
        "prefill_ms, decode_tok_s, kv_cache_blocks_used, kv_cache_hit_rate, and an array "
        "of per_step_metrics where each element records step_idx, batch_size, route_mode "
        "(one of prefill_tiled, decode_per_token, or mixed_split), max_abs_diff, and "
        "coarse_kl_lower_bound. Provide a realistic sample payload with three steps, "
        "and explain how downstream ingestion pipelines should validate floating-point "
        "NaN/Inf values, schema versioning, and backward-compatible optional fields."
    ),
    "history_essay": (
        "Analyze the economic and technological factors that transformed maritime trade "
        "between the Mediterranean world and the Indian Ocean from the first century CE "
        "through the fifteenth century. Discuss how knowledge of seasonal monsoon wind "
        "patterns enabled direct open-water crossings between the Red Sea and the Malabar "
        "Coast, the role of port cities such as Berenike, Aden, Hormuz, Calicut, and Malacca "
        "as entrepots, and how improvements in ship construction—from sewn-plank dhows to "
        "lateen sails and magnetic compasses—shaped cargo capacity, insurance customs, "
        "and state taxation. Contrast the decentralized merchant networks of the Indian Ocean "
        "with the armed-trade monopolies introduced after 1498."
    ),
}


def compute_coarse_kl_lower_bound(
    ref_top: dict[int, float],
    cand_top: dict[int, float],
    eps: float = 1e-12,
) -> tuple[float, float, int]:
    """DPI-valid coarse-KL lower bound matching kvfuzz.oracle.differential."""
    def _to_probs(top: dict[int, float]) -> dict[int, float]:
        probs = {k: min(1.0, max(0.0, math.exp(lp))) for k, lp in top.items()}
        total = sum(probs.values())
        if total > 1.0:
            scale = 1.0 / total
            probs = {k: p * scale for k, p in probs.items()}
        return probs

    p_probs = _to_probs(ref_top)
    q_probs = _to_probs(cand_top)
    shared = set(ref_top.keys()) & set(cand_top.keys())
    linf_shared = max((abs(ref_top[t] - cand_top[t]) for t in shared), default=0.0)

    p_shared_sum = sum(p_probs[t] for t in shared)
    q_shared_sum = sum(q_probs[t] for t in shared)
    p_tail = max(0.0, 1.0 - sum(p_probs.values()))
    q_tail = max(0.0, 1.0 - sum(q_probs.values()))
    p_other = max(0.0, p_tail + sum(p_probs[t] for t in p_probs if t not in shared))
    q_other = max(0.0, q_tail + sum(q_probs[t] for t in q_probs if t not in shared))
    if abs((p_shared_sum + p_other) - 1.0) > 1e-12:
        p_other = max(0.0, 1.0 - p_shared_sum)
    if abs((q_shared_sum + q_other) - 1.0) > 1e-12:
        q_other = max(0.0, 1.0 - q_shared_sum)

    kl = 0.0
    for t in shared:
        p_val = p_probs[t]
        if p_val > 0.0:
            kl += p_val * math.log(p_val / max(q_probs[t], eps))
    if p_other > 0.0:
        kl += p_other * math.log(p_other / max(q_other, eps))
    if kl < 0.0 or (kl < 1e-15 and linf_shared == 0.0 and ref_top == cand_top):
        kl = 0.0
    return (kl, linf_shared, len(shared))


def dequantize_model_to_f32(model: nn.Module) -> nn.Module:
    """Replace all QuantizedLinear/QuantizedEmbedding with float32 modules."""
    def _convert(mod: nn.Module) -> nn.Module:
        if isinstance(mod, nn.QuantizedLinear):
            w = mx.dequantize(
                mod.weight,
                mod.scales,
                mod.biases,
                group_size=mod.group_size,
                bits=mod.bits,
                mode=getattr(mod, "mode", "affine"),
                dtype=mx.float32,
            )
            out_dims, in_dims = w.shape
            has_bias = "bias" in mod
            lin = nn.Linear(in_dims, out_dims, bias=has_bias)
            lin.weight = w
            if has_bias:
                lin.bias = mod.bias.astype(mx.float32)
            return lin
        if isinstance(mod, nn.QuantizedEmbedding):
            w = mx.dequantize(
                mod.weight,
                mod.scales,
                mod.biases,
                group_size=mod.group_size,
                bits=mod.bits,
                mode=getattr(mod, "mode", "affine"),
                dtype=mx.float32,
            )
            num_emb, dims = w.shape
            emb = nn.Embedding(num_emb, dims)
            emb.weight = w
            return emb
        return mod

    def _walk(module: Any) -> Any:
        if isinstance(module, nn.Module):
            for k, v in list(module.items()):
                if isinstance(v, nn.Module):
                    converted = _convert(v)
                    if converted is not v:
                        module[k] = converted
                    else:
                        _walk(v)
                elif isinstance(v, list):
                    for idx, item in enumerate(v):
                        if isinstance(item, nn.Module):
                            c = _convert(item)
                            if c is not item:
                                v[idx] = c
                            else:
                                _walk(item)
                elif isinstance(v, dict):
                    for dk, dv in list(v.items()):
                        if isinstance(dv, nn.Module):
                            c = _convert(dv)
                            if c is not dv:
                                v[dk] = c
                            else:
                                _walk(dv)
        return module

    _walk(model)
    model.update(tree_map(lambda p: p.astype(mx.float32) if isinstance(p, mx.array) else p, model.parameters()))
    mx.eval(model.parameters())
    return model


def forward_unchunked(model: Any, ids: list[int]) -> mx.array:
    x = mx.array(ids)[None, :]
    logits = model(x)
    mx.eval(logits)
    return logits[0]


def forward_chunked(model: Any, ids: list[int], chunk_size: int = 128) -> mx.array:
    cache = make_prompt_cache(model)
    chunks = []
    for start in range(0, len(ids), chunk_size):
        chunk = mx.array(ids[start : start + chunk_size])[None, :]
        out = model(chunk, cache=cache)
        mx.eval(out, [c.state for c in cache])
        chunks.append(out[0])
    return mx.concatenate(chunks, axis=0)


def extract_top_k_logprobs(logits_2d: mx.array, k: int = 5) -> list[dict[int, float]]:
    """Compute log_softmax in float32 and extract top-k {token_id: logprob} per position."""
    l32 = logits_2d.astype(mx.float32)
    lp = l32 - mx.logsumexp(l32, axis=-1, keepdims=True)
    top_idx = mx.argpartition(-lp, kth=k - 1, axis=-1)[:, :k]
    top_vals = mx.take_along_axis(lp, top_idx, axis=-1)
    mx.eval(top_idx, top_vals)
    idx_list = top_idx.tolist()
    val_list = top_vals.tolist()
    return [dict(zip(idxs, vals)) for idxs, vals in zip(idx_list, val_list)]


def compare_against_f32(
    cand_logits: mx.array,
    ref_logits: mx.array,
    ref_top5: list[dict[int, float]],
) -> dict[str, Any]:
    cand_f32 = cand_logits.astype(mx.float32)
    ref_f32 = ref_logits.astype(mx.float32)

    abs_diff = mx.abs(cand_f32 - ref_f32)
    mean_abs_err = float(mx.mean(abs_diff).item())
    max_abs_err = float(mx.max(abs_diff).item())

    cand_lp = cand_f32 - mx.logsumexp(cand_f32, axis=-1, keepdims=True)
    ref_lp = ref_f32 - mx.logsumexp(ref_f32, axis=-1, keepdims=True)
    lp_diff = mx.abs(cand_lp - ref_lp)
    lp_mean_abs_err = float(mx.mean(lp_diff).item())
    lp_max_abs_err = float(mx.max(lp_diff).item())

    cand_top1 = mx.argmax(cand_f32, axis=-1)
    ref_top1 = mx.argmax(ref_f32, axis=-1)
    mx.eval(cand_top1, ref_top1)
    c_t1 = cand_top1.tolist()
    r_t1 = ref_top1.tolist()
    top1_agree = sum(int(a == b) for a, b in zip(c_t1, r_t1)) / len(r_t1)

    cand_top5 = extract_top_k_logprobs(cand_logits, k=5)
    kls = [compute_coarse_kl_lower_bound(r, c)[0] for r, c in zip(ref_top5, cand_top5)]
    max_kl = max(kls)
    mean_kl = sum(kls) / len(kls)
    last_kl = kls[-1]

    return {
        "mean_abs_err": mean_abs_err,
        "max_abs_err": max_abs_err,
        "logprob_mean_abs_err": lp_mean_abs_err,
        "logprob_max_abs_err": lp_max_abs_err,
        "coarse_kl_vs_f32_max": max_kl,
        "coarse_kl_vs_f32_mean": mean_kl,
        "coarse_kl_vs_f32_last": last_kl,
        "top1_agreement_vs_f32": top1_agree,
        "last_token_top1_agree": c_t1[-1] == r_t1[-1],
    }


def worker(mode: str, tmp_dir: str) -> None:
    model, tok = load(MODEL_ID)
    prompts = {"op_002": OP_002_PROMPT, **DIVERSE_PROMPTS}
    tmp = Path(tmp_dir)

    if mode == "f32":
        model = dequantize_model_to_f32(model)
        # Verify all weights are float32
        dtypes = {str(p.dtype) for _, p in tree_flatten(model.parameters())}
        assert dtypes == {"mlx.core.float32"}, f"Expected only float32, got {dtypes}"
        meta = {}
        for name, text in prompts.items():
            ids = tok.encode(text)
            logits = forward_unchunked(model, ids)
            mx.save(str(tmp / f"f32_{name}.npy"), logits)
            meta[name] = len(ids)
        (tmp / "meta.json").write_text(json.dumps(meta))
        return

    ref_meta = json.loads((tmp / "meta.json").read_text())
    results: dict[str, Any] = {}
    for name, text in prompts.items():
        ids = tok.encode(text)
        assert len(ids) == ref_meta[name]
        ref_logits = mx.load(str(tmp / f"f32_{name}.npy"))
        ref_top5 = extract_top_k_logprobs(ref_logits, k=5)

        unchunked_logits = forward_unchunked(model, ids)
        chunked_logits = forward_chunked(model, ids, chunk_size=128)

        # Also check chunked vs unchunked difference
        diff_cu = float(mx.max(mx.abs(unchunked_logits.astype(mx.float32) - chunked_logits.astype(mx.float32))).item())

        results[name] = {
            "seq_len": len(ids),
            "unchunked_vs_f32": compare_against_f32(unchunked_logits, ref_logits, ref_top5),
            "chunked_128_vs_f32": compare_against_f32(chunked_logits, ref_logits, ref_top5),
            "chunked_vs_unchunked_max_abs": diff_cu,
        }
    (tmp / f"res_{mode}.json").write_text(json.dumps(results, indent=2))


def main() -> None:
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        worker(sys.argv[2], sys.argv[3])
        return

    tmp_dir = Path("/Users/xapqrt/.gemini/antigravity/scratch/kvfuzz/artifacts/mlx_batch_invariant/_tmp_f32")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    py = sys.executable
    env_base = os.environ.copy()

    for mode, flag in [("f32", "0"), ("stock_0", "0"), ("invariant_1", "1")]:
        env = env_base.copy()
        env["MLX_BATCH_INVARIANT"] = flag
        print(f"Running worker {mode} (MLX_BATCH_INVARIANT={flag})...", flush=True)
        subprocess.run(
            [py, __file__, "--worker", mode, str(tmp_dir)],
            env=env,
            check=True,
        )

    stock_res = json.loads((tmp_dir / "res_stock_0.json").read_text())
    inv_res = json.loads((tmp_dir / "res_invariant_1.json").read_text())

    # Clean up .npy files to keep artifacts lean
    for p in tmp_dir.glob("*.npy"):
        p.unlink()
    for p in tmp_dir.glob("*.json"):
        p.unlink()
    tmp_dir.rmdir()

    def _agg(res: dict[str, Any], key: str) -> dict[str, float]:
        vals = [v[key] for v in res.values()]
        return {
            "mean_abs_err_avg": sum(x["mean_abs_err"] for x in vals) / len(vals),
            "max_abs_err_worst": max(x["max_abs_err"] for x in vals),
            "coarse_kl_vs_f32_mean_avg": sum(x["coarse_kl_vs_f32_mean"] for x in vals) / len(vals),
            "coarse_kl_vs_f32_max_worst": max(x["coarse_kl_vs_f32_max"] for x in vals),
            "top1_agreement_vs_f32_avg": sum(x["top1_agreement_vs_f32"] for x in vals) / len(vals),
        }

    out = {
        "model": MODEL_ID,
        "prompts": list(stock_res.keys()),
        "summary": {
            "stock_unchunked_vs_f32": _agg(stock_res, "unchunked_vs_f32"),
            "stock_chunked_128_vs_f32": _agg(stock_res, "chunked_128_vs_f32"),
            "invariant_unchunked_vs_f32": _agg(inv_res, "unchunked_vs_f32"),
            "invariant_chunked_128_vs_f32": _agg(inv_res, "chunked_128_vs_f32"),
        },
        "per_prompt": {
            name: {
                "seq_len": stock_res[name]["seq_len"],
                "stock": stock_res[name],
                "invariant": inv_res[name],
            }
            for name in stock_res
        },
    }
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"Wrote {OUT_PATH}")
    print(json.dumps(out["summary"], indent=2))


if __name__ == "__main__":
    main()
