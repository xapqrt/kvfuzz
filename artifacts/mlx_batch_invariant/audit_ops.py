#!/usr/bin/env python3
"""Empirical op-by-op batch-invariance sweep on stock MLX & vllm_metal."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache
from vllm_metal.metal import get_ops

M_LIST = [
    1,
    2,
    3,
    4,
    7,
    8,
    15,
    16,
    17,
    31,
    32,
    33,
    63,
    64,
    65,
    96,
    102,
    127,
    128,
    129,
    169,
    256,
    512,
    2048,
    2150,
]

OUT_PATH = Path(
    "/Users/xapqrt/.gemini/antigravity/scratch/kvfuzz/artifacts/mlx_batch_invariant/op_audit_stock.json"
)


def compare_tensors(a: mx.array, b: mx.array) -> dict[str, Any]:
    """Compare two MLX arrays for abs diff, bitwise equality, and rel error."""
    mx.eval(a, b)
    a_f32 = a.astype(mx.float32)
    b_f32 = b.astype(mx.float32)
    abs_diff = mx.abs(a_f32 - b_f32)
    max_abs = float(mx.max(abs_diff).item())
    mean_abs = float(mx.mean(abs_diff).item())

    denom = mx.maximum(mx.abs(b_f32), 1e-8)
    max_rel = float(mx.max(abs_diff / denom).item())

    if a.dtype in (mx.bfloat16, mx.float16) and b.dtype == a.dtype:
        eq = a.view(mx.uint16) == b.view(mx.uint16)
    elif a.dtype == mx.float32 and b.dtype == mx.float32:
        eq = a.view(mx.uint32) == b.view(mx.uint32)
    else:
        eq = a == b
    bitwise_eq = int(mx.sum(eq).item())
    total = int(a.size)

    return {
        "max_abs_diff": max_abs,
        "mean_abs_diff": mean_abs,
        "max_rel_err": max_rel,
        "bitwise_equal_count": bitwise_eq,
        "total_elements": total,
        "bitwise_equal": bitwise_eq == total,
    }


def sweep_op(
    name: str,
    x_ref: mx.array,
    op_fn: Callable[[mx.array], mx.array],
    m_list: list[int] = M_LIST,
) -> dict[str, Any]:
    """Run op(X_ref[:M]) vs op(X_ref)[:M] across m_list."""
    y_ref = op_fn(x_ref)
    mx.eval(y_ref)

    per_m: dict[str, Any] = {}
    worst_max_abs = 0.0
    any_non_bitwise = False
    for m in m_list:
        y_m = op_fn(x_ref[:m])
        stats = compare_tensors(y_m, y_ref[:m])
        per_m[str(m)] = stats
        if stats["max_abs_diff"] > worst_max_abs:
            worst_max_abs = stats["max_abs_diff"]
        if not stats["bitwise_equal"]:
            any_non_bitwise = True

    return {
        "op": name,
        "input_shape": list(x_ref.shape),
        "output_shape": list(y_ref.shape),
        "dtype": str(x_ref.dtype),
        "all_bitwise_equal": not any_non_bitwise,
        "worst_max_abs_diff": worst_max_abs,
        "per_m": per_m,
    }


def run_op_sweeps(model: Any) -> dict[str, Any]:
    """Sweep quantized_matmul, matmul, rms_norm, and softmax across M_LIST."""
    results: dict[str, Any] = {}
    q_proj = model.model.layers[0].self_attn.q_proj
    down_proj = model.model.layers[0].mlp.down_proj
    norm_w = model.model.layers[0].input_layernorm.weight

    m_max = max(M_LIST)
    dtypes = [("bfloat16", mx.bfloat16), ("float16", mx.float16)]

    for dt_name, dt in dtypes:
        mx.random.seed(101)
        x_1024 = mx.random.normal((m_max, 1024)).astype(dt)
        x_3072 = mx.random.normal((m_max, 3072)).astype(dt)
        x_128 = mx.random.normal((m_max, 128)).astype(dt)
        x_vocab = mx.random.normal((m_max, 151936)).astype(dt)

        w_lm_head = (mx.random.normal((151936, 1024)) * 0.02).astype(dt)
        w_1024_3072 = (mx.random.normal((3072, 1024)) * 0.02).astype(dt)
        w_3072_1024 = (mx.random.normal((1024, 3072)) * 0.02).astype(dt)

        qp_scales = q_proj.scales.astype(dt)
        qp_biases = q_proj.biases.astype(dt)
        dp_scales = down_proj.scales.astype(dt)
        dp_biases = down_proj.biases.astype(dt)
        nw = norm_w.astype(dt)

        mx.eval(
            x_1024,
            x_3072,
            x_128,
            x_vocab,
            w_lm_head,
            w_1024_3072,
            w_3072_1024,
            qp_scales,
            qp_biases,
            dp_scales,
            dp_biases,
            nw,
        )

        # 1. mx.quantized_matmul (q_proj: 1024 -> 2048, down_proj: 3072 -> 1024)
        results[f"quantized_matmul_q_proj_{dt_name}"] = sweep_op(
            f"quantized_matmul_q_proj_{dt_name}",
            x_1024,
            lambda x, w=q_proj.weight, s=qp_scales, b=qp_biases: mx.quantized_matmul(
                x, w, s, b, transpose=True, group_size=64, bits=4
            ),
        )
        results[f"quantized_matmul_down_proj_{dt_name}"] = sweep_op(
            f"quantized_matmul_down_proj_{dt_name}",
            x_3072,
            lambda x, w=down_proj.weight, s=dp_scales, b=dp_biases: mx.quantized_matmul(
                x, w, s, b, transpose=True, group_size=64, bits=4
            ),
        )

        # 2. mx.matmul (lm_head 1024->151936, linear 1024->3072, linear 3072->1024)
        results[f"matmul_lm_head_{dt_name}"] = sweep_op(
            f"matmul_lm_head_{dt_name}",
            x_1024,
            lambda x, wt=w_lm_head.T: mx.matmul(x, wt),
        )
        results[f"matmul_linear_1024_3072_{dt_name}"] = sweep_op(
            f"matmul_linear_1024_3072_{dt_name}",
            x_1024,
            lambda x, wt=w_1024_3072.T: mx.matmul(x, wt),
        )
        results[f"matmul_linear_3072_1024_{dt_name}"] = sweep_op(
            f"matmul_linear_3072_1024_{dt_name}",
            x_3072,
            lambda x, wt=w_3072_1024.T: mx.matmul(x, wt),
        )

        # 3. mx.fast.rms_norm
        results[f"fast_rms_norm_1024_{dt_name}"] = sweep_op(
            f"fast_rms_norm_1024_{dt_name}",
            x_1024,
            lambda x, w=nw: mx.fast.rms_norm(x, w, 1e-6),
        )

        # 4. mx.softmax (head_dim=128 and vocab=151936)
        results[f"softmax_head_128_{dt_name}"] = sweep_op(
            f"softmax_head_128_{dt_name}",
            x_128,
            lambda x: mx.softmax(x, axis=-1),
        )
        results[f"softmax_vocab_151936_{dt_name}"] = sweep_op(
            f"softmax_vocab_151936_{dt_name}",
            x_vocab,
            lambda x: mx.softmax(x, axis=-1),
        )

    return results


def run_paged_attention_audit() -> dict[str, Any]:
    """Audit vllm_metal paged_attention_primitive under batched decode."""
    ops = get_ops()
    block_size = 16
    num_kv_heads = 8
    num_q_heads = 16
    head_dim = 128
    scale = 1.0 / (head_dim**0.5)

    # Context lengths: target seq is 64; other seqs vary among [17, 64, 128, 200]
    other_lens_pool = [17, 128, 200, 64, 17, 128, 200]
    target_len = 64

    # Allocate enough blocks for 8 seqs up to 200 tokens (13 blocks each = 104 blocks)
    num_blocks = 128
    results: dict[str, Any] = {}

    for dt_name, dt in [("bfloat16", mx.bfloat16), ("float16", mx.float16)]:
        mx.random.seed(202)
        k_cache = mx.random.normal((num_blocks, block_size, num_kv_heads, head_dim)).astype(dt)
        v_cache = mx.random.normal((num_blocks, block_size, num_kv_heads, head_dim)).astype(dt)
        q_all = mx.random.normal((8, num_q_heads, head_dim)).astype(dt)
        mx.eval(k_cache, v_cache, q_all)

        # Assign disjoint physical blocks per sequence
        seq_lens_all = [target_len] + other_lens_pool
        seq_block_lists: list[list[int]] = []
        next_blk = 0
        for sl in seq_lens_all:
            n_blks = (sl + block_size - 1) // block_size
            seq_block_lists.append(list(range(next_blk, next_blk + n_blks)))
            next_blk += n_blks

        def run_batch(n_seqs: int) -> mx.array:
            lens = seq_lens_all[:n_seqs]
            max_len = max(lens)
            max_blks = (max_len + block_size - 1) // block_size
            bt_rows = []
            for i in range(n_seqs):
                row = seq_block_lists[i] + [0] * (max_blks - len(seq_block_lists[i]))
                bt_rows.append(row)
            bt = mx.array(bt_rows, dtype=mx.int32)
            sl_arr = mx.array(lens, dtype=mx.int32)
            cu = mx.arange(0, n_seqs + 1, dtype=mx.int32)
            out = ops.paged_attention_primitive(
                q_all[:n_seqs],
                k_cache,
                v_cache,
                num_kv_heads,
                scale,
                0.0,
                bt,
                sl_arr,
                cu,
                block_size,
                max_len,
                -1,
                num_decode_requests=n_seqs,
                num_decode_tokens=n_seqs,
                max_decode_context_len=max_len,
            )
            mx.eval(out)
            return out

        ref_out = run_batch(1)
        per_num_seqs: dict[str, Any] = {}
        for n in [1, 2, 4, 8]:
            batched_out = run_batch(n)
            stats = compare_tensors(batched_out[:1], ref_out[:1])
            stats["seq_lens"] = seq_lens_all[:n]
            per_num_seqs[str(n)] = stats

        results[dt_name] = {
            "target_seq_len": target_len,
            "all_bitwise_equal": all(v["bitwise_equal"] for v in per_num_seqs.values()),
            "per_num_seqs": per_num_seqs,
        }

    return results


def run_mlx_lm_baseline(model: Any, tokenizer: Any) -> dict[str, Any]:
    """Measure end-to-end mlx_lm logit and logprob diffs across prefix lengths and chunking."""
    base_text = (
        "In numerical linear algebra on GPU accelerators, floating-point addition is "
        "non-associative, which means parallel reductions over different tile sizes or "
        "batch dimensions can produce slightly different rounding results. "
    ) * 10
    token_ids = tokenizer.encode(base_text)[:169]
    assert len(token_ids) == 169, f"Expected 169 tokens, got {len(token_ids)}"
    tokens = mx.array(token_ids, dtype=mx.int32)

    logits_full = model(tokens[None, :])
    mx.eval(logits_full)
    logprobs_full = nn.log_softmax(logits_full.astype(mx.float32), axis=-1)
    mx.eval(logprobs_full)

    prefix_results: dict[str, Any] = {}
    for m in [1, 16, 64, 128]:
        logits_m = model(tokens[:m][None, :])
        mx.eval(logits_m)
        logprobs_m = nn.log_softmax(logits_m.astype(mx.float32), axis=-1)
        mx.eval(logprobs_m)

        all_logit_stats = compare_tensors(logits_m[0], logits_full[0, :m])
        all_lp_stats = compare_tensors(logprobs_m[0], logprobs_full[0, :m])
        last_logit_stats = compare_tensors(logits_m[0, -1], logits_full[0, m - 1])
        last_lp_stats = compare_tensors(logprobs_m[0, -1], logprobs_full[0, m - 1])

        prefix_results[str(m)] = {
            "all_positions_logits": all_logit_stats,
            "all_positions_logprobs": all_lp_stats,
            "last_position_logits": last_logit_stats,
            "last_position_logprobs": last_lp_stats,
        }

    # Chunked (128 + 41) vs Full (169)
    cache = make_prompt_cache(model)
    logits_c1 = model(tokens[:128][None, :], cache=cache)
    mx.eval(logits_c1, *[c.state for c in cache])
    logits_c2 = model(tokens[128:169][None, :], cache=cache)
    mx.eval(logits_c2)
    logits_chunked = mx.concatenate([logits_c1, logits_c2], axis=1)
    logprobs_chunked = nn.log_softmax(logits_chunked.astype(mx.float32), axis=-1)
    mx.eval(logits_chunked, logprobs_chunked)

    chunked_vs_full = {
        "all_positions_logits": compare_tensors(logits_chunked[0], logits_full[0]),
        "all_positions_logprobs": compare_tensors(logprobs_chunked[0], logprobs_full[0]),
        "chunk2_positions_logits": compare_tensors(logits_chunked[0, 128:], logits_full[0, 128:]),
        "chunk2_positions_logprobs": compare_tensors(
            logprobs_chunked[0, 128:], logprobs_full[0, 128:]
        ),
        "last_position_logits": compare_tensors(logits_chunked[0, -1], logits_full[0, -1]),
        "last_position_logprobs": compare_tensors(logprobs_chunked[0, -1], logprobs_full[0, -1]),
    }

    return {
        "model_id": "mlx-community/Qwen3-0.6B-4bit",
        "seq_len_ref": 169,
        "prefix_vs_full": prefix_results,
        "chunked_128_plus_41_vs_full_169": chunked_vs_full,
    }


def main() -> None:
    t0 = time.time()
    print(f"Loading model mlx-community/Qwen3-0.6B-4bit with {sys.executable}...")
    model, tokenizer = load("mlx-community/Qwen3-0.6B-4bit")

    print("Running op sweeps across M_LIST...")
    op_sweeps = run_op_sweeps(model)

    print("Running paged_attention_primitive audit...")
    pa_audit = run_paged_attention_audit()

    print("Running mlx_lm end-to-end baseline...")
    e2e_baseline = run_mlx_lm_baseline(model, tokenizer)

    payload = {
        "meta": {
            "python": sys.executable,
            "mlx_version": getattr(mx, "__version__", "unknown"),
            "device": str(mx.default_device()),
            "m_list": M_LIST,
            "elapsed_sec": round(time.time() - t0, 2),
        },
        "op_sweeps": op_sweeps,
        "paged_attention_primitive": pa_audit,
        "mlx_lm_baseline": e2e_baseline,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(f"Wrote {OUT_PATH} in {payload['meta']['elapsed_sec']}s")


if __name__ == "__main__":
    main()
