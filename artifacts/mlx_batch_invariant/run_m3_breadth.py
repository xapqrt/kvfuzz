#!/usr/bin/env python3
"""M3 Task 2: Multi-Quant, gather_qmm, and Second-Architecture Breadth Sweep."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Callable

import mlx.core as mx
import mlx.nn as nn

OUT_PATH = Path(
    "/Users/xapqrt/.gemini/antigravity/scratch/kvfuzz/artifacts/mlx_batch_invariant/breadth_audit.json"
)

M_LIST_512 = [1, 3, 7, 15, 16, 17, 32, 33, 64, 65, 128, 129, 256, 512]
M_LIST_256 = [1, 3, 7, 15, 16, 17, 32, 33, 64, 65, 128, 129, 256]


def compare_tensors(a: mx.array, b: mx.array) -> dict[str, Any]:
    mx.eval(a, b)
    a_f32 = a.astype(mx.float32)
    b_f32 = b.astype(mx.float32)
    max_abs = float(mx.max(mx.abs(a_f32 - b_f32)).item())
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
        "bitwise_equal": bitwise_eq == total,
    }


def sweep(
    x_ref: mx.array,
    op_fn: Callable[[mx.array], mx.array],
    m_list: list[int],
    slice_fn: Callable[[mx.array, int], mx.array] | None = None,
) -> dict[str, Any]:
    y_ref = op_fn(x_ref)
    mx.eval(y_ref)
    worst = 0.0
    all_bitwise = True
    failed_m: list[int] = []
    for m in m_list:
        x_m = x_ref[:m] if slice_fn is None else slice_fn(x_ref, m)
        y_m = op_fn(x_m)
        st = compare_tensors(y_m, y_ref[:m])
        if st["max_abs_diff"] > worst:
            worst = st["max_abs_diff"]
        if not st["bitwise_equal"]:
            all_bitwise = False
            failed_m.append(m)
    return {
        "worst_max_abs_diff": worst,
        "all_bitwise_equal": all_bitwise,
        "failed_m": failed_m,
    }


def run_multi_quant_sweep() -> dict[str, Any]:
    results: dict[str, Any] = {}
    K, N = 1024, 1024
    mx.random.seed(42)
    w_base = mx.random.normal((N, K)).astype(mx.float32) * 0.02

    configs: list[tuple[str, int, int]] = []
    for bits in [3, 4, 8]:
        for gs in [32, 64, 128]:
            configs.append(("affine", bits, gs))
    configs.append(("mxfp4", 4, 32))
    configs.append(("nvfp4", 4, 16))

    for dtype_name, dtype in [("bfloat16", mx.bfloat16), ("float16", mx.float16)]:
        x_ref = (mx.random.normal((512, K)) * 0.5).astype(dtype)
        for mode, bits, gs in configs:
            key = f"{mode}_b{bits}_gs{gs}_{dtype_name}"
            try:
                q_out = mx.quantize(w_base.astype(dtype), group_size=gs, bits=bits, mode=mode)
                if len(q_out) == 3:
                    wq, scales, biases = q_out
                else:
                    wq, scales = q_out
                    biases = None
                mx.eval(wq, scales)
                if biases is not None:
                    mx.eval(biases)

                def _op(x: mx.array, _wq=wq, _sc=scales, _bi=biases, _gs=gs, _b=bits, _m=mode) -> mx.array:
                    return mx.quantized_matmul(
                        x, _wq, scales=_sc, biases=_bi, transpose=True, group_size=_gs, bits=_b, mode=_m
                    )

                res = sweep(x_ref, _op, M_LIST_512)
                res["supported"] = True
                results[key] = res
            except Exception as exc:
                results[key] = {"supported": False, "error": str(exc)}
    return results


def run_gather_qmm_sweep() -> dict[str, Any]:
    results: dict[str, Any] = {}
    E, K, N = 8, 1024, 2048
    mx.random.seed(123)
    w_base = mx.random.normal((E, N, K)).astype(mx.float32) * 0.02

    for dtype_name, dtype in [("bfloat16", mx.bfloat16), ("float16", mx.float16)]:
        wq, scales, biases = mx.quantize(w_base.astype(dtype), group_size=64, bits=4, mode="affine")
        mx.eval(wq, scales, biases)

        # Pattern A: (1, M, K) with rhs_indices=[3] -> exercises gather_qmv (M < vector_limit) vs gather_qmm (M >= vector_limit)
        x_1mk = (mx.random.normal((1, 256, K)) * 0.5).astype(dtype)
        rhs_single = mx.array([3], dtype=mx.uint32)
        mx.eval(x_1mk, rhs_single)
        key = f"gather_qmm_1mk_single_expert_{dtype_name}"
        y_ref = mx.gather_qmm(
            x_1mk, wq, scales, biases, rhs_indices=rhs_single, transpose=True,
            group_size=64, bits=4, mode="affine",
        )
        mx.eval(y_ref)
        worst = 0.0
        all_bw = True
        failed_m = []
        for m in M_LIST_256:
            y_m = mx.gather_qmm(
                x_1mk[:, :m, :], wq, scales, biases, rhs_indices=rhs_single, transpose=True,
                group_size=64, bits=4, mode="affine",
            )
            st = compare_tensors(y_m, y_ref[:, :m, :])
            worst = max(worst, st["max_abs_diff"])
            if not st["bitwise_equal"]:
                all_bw = False
                failed_m.append(m)
        results[key] = {"worst_max_abs_diff": worst, "all_bitwise_equal": all_bw, "failed_m": failed_m}

        # Pattern B: (M, 1, K) with 1D rhs_indices (sorted and unsorted) -> exercises gather_qmv vs gather_qmm_rhs
        x_3d = (mx.random.normal((256, 1, K)) * 0.5).astype(dtype)
        rhs_sorted = mx.sort(mx.random.randint(0, E, (256,)))
        rhs_unsorted = mx.random.randint(0, E, (256,))
        mx.eval(x_3d, rhs_sorted, rhs_unsorted)

        for label, rhs, is_sorted in [
            ("3d_rhs_sorted", rhs_sorted, True),
            ("3d_rhs_unsorted", rhs_unsorted, False),
        ]:
            key = f"gather_qmm_{label}_{dtype_name}"
            y_ref = mx.gather_qmm(
                x_3d, wq, scales, biases, rhs_indices=rhs, transpose=True,
                group_size=64, bits=4, mode="affine", sorted_indices=is_sorted,
            )
            mx.eval(y_ref)
            worst = 0.0
            all_bw = True
            failed_m = []
            for m in M_LIST_256:
                y_m = mx.gather_qmm(
                    x_3d[:m], wq, scales, biases, rhs_indices=rhs[:m], transpose=True,
                    group_size=64, bits=4, mode="affine", sorted_indices=is_sorted,
                )
                st = compare_tensors(y_m, y_ref[:m])
                worst = max(worst, st["max_abs_diff"])
                if not st["bitwise_equal"]:
                    all_bw = False
                    failed_m.append(m)
            results[key] = {"worst_max_abs_diff": worst, "all_bitwise_equal": all_bw, "failed_m": failed_m}

    return results


def make_qlinear(in_dims: int, out_dims: int, dtype: mx.Dtype) -> nn.QuantizedLinear:
    lin = nn.Linear(in_dims, out_dims, bias=False)
    lin.weight = (mx.random.normal((out_dims, in_dims)) * 0.02).astype(dtype)
    qlin = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=4, mode="affine")
    mx.eval(qlin.parameters())
    return qlin


class QuantLlama3Block(nn.Module):
    def __init__(self, hidden: int = 2048, inter: int = 5632, n_heads: int = 32, n_kv: int = 8, dtype: mx.Dtype = mx.bfloat16):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv = n_kv
        self.head_dim = hidden // n_heads
        self.scale = self.head_dim ** -0.5
        self.in_norm = nn.RMSNorm(hidden, eps=1e-5)
        self.post_norm = nn.RMSNorm(hidden, eps=1e-5)
        self.q_proj = make_qlinear(hidden, n_heads * self.head_dim, dtype)
        self.k_proj = make_qlinear(hidden, n_kv * self.head_dim, dtype)
        self.v_proj = make_qlinear(hidden, n_kv * self.head_dim, dtype)
        self.o_proj = make_qlinear(n_heads * self.head_dim, hidden, dtype)
        self.gate_proj = make_qlinear(hidden, inter, dtype)
        self.up_proj = make_qlinear(hidden, inter, dtype)
        self.down_proj = make_qlinear(inter, hidden, dtype)
        self.rope = nn.RoPE(self.head_dim, traditional=False, base=500000.0)

    def __call__(self, x: mx.array) -> mx.array:
        B, L, _ = x.shape
        h = self.in_norm(x)
        q = self.q_proj(h).reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(h).reshape(B, L, self.n_kv, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(h).reshape(B, L, self.n_kv, self.head_dim).transpose(0, 2, 1, 3)
        q = self.rope(q)
        k = self.rope(k)
        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask="causal")
        attn = attn.transpose(0, 2, 1, 3).reshape(B, L, -1)
        x = x + self.o_proj(attn)
        h2 = self.post_norm(x)
        mlp = self.down_proj(nn.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x + mlp


class QuantGemma2Block(nn.Module):
    def __init__(self, hidden: int = 2048, inter: int = 4096, n_heads: int = 16, n_kv: int = 8, dtype: mx.Dtype = mx.bfloat16):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv = n_kv
        self.head_dim = hidden // n_heads
        self.scale = self.head_dim ** -0.5
        self.in_norm = nn.RMSNorm(hidden, eps=1e-6)
        self.post_attn_norm = nn.RMSNorm(hidden, eps=1e-6)
        self.pre_ff_norm = nn.RMSNorm(hidden, eps=1e-6)
        self.post_ff_norm = nn.RMSNorm(hidden, eps=1e-6)
        self.q_proj = make_qlinear(hidden, n_heads * self.head_dim, dtype)
        self.k_proj = make_qlinear(hidden, n_kv * self.head_dim, dtype)
        self.v_proj = make_qlinear(hidden, n_kv * self.head_dim, dtype)
        self.o_proj = make_qlinear(n_heads * self.head_dim, hidden, dtype)
        self.gate_proj = make_qlinear(hidden, inter, dtype)
        self.up_proj = make_qlinear(hidden, inter, dtype)
        self.down_proj = make_qlinear(inter, hidden, dtype)
        self.rope = nn.RoPE(self.head_dim, traditional=False, base=10000.0)

    def __call__(self, x: mx.array) -> mx.array:
        B, L, _ = x.shape
        h = self.in_norm(x)
        q = self.q_proj(h).reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(h).reshape(B, L, self.n_kv, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(h).reshape(B, L, self.n_kv, self.head_dim).transpose(0, 2, 1, 3)
        q = self.rope(q)
        k = self.rope(k)
        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask="causal")
        attn = attn.transpose(0, 2, 1, 3).reshape(B, L, -1)
        x = x + self.post_attn_norm(self.o_proj(attn))
        h2 = self.pre_ff_norm(x)
        mlp = self.down_proj(nn.gelu_approx(self.gate_proj(h2)) * self.up_proj(h2))
        return x + self.post_ff_norm(mlp)


def run_second_arch_sweep() -> dict[str, Any]:
    results: dict[str, Any] = {}
    mx.random.seed(999)
    L = 16

    for arch_name, hidden, inter, cls in [
        ("llama3_4layer_2048_5632", 2048, 5632, QuantLlama3Block),
        ("gemma2_4layer_4096_5632", 4096, 5632, QuantGemma2Block),
    ]:
        for dtype_name, dtype in [("bfloat16", mx.bfloat16)]:
            layers = [cls(hidden=hidden, inter=inter, dtype=dtype) for _ in range(4)]
            for ly in layers:
                ly.set_dtype(dtype)
            mx.eval([ly.parameters() for ly in layers])
            x_ref = (mx.random.normal((256, L, hidden)) * 0.1).astype(dtype)
            mx.eval(x_ref)

            def _fwd(x: mx.array, _layers=layers) -> mx.array:
                h = x
                for ly in _layers:
                    h = ly(h)
                return h

            results[f"{arch_name}_{dtype_name}"] = sweep(x_ref, _fwd, M_LIST_256)
    return results


def main() -> None:
    if os.environ.get("MLX_BATCH_INVARIANT") != "1":
        print("WARNING: MLX_BATCH_INVARIANT is not 1", file=sys.stderr)

    dev = mx.device_info()
    print("Running multi-quant sweep...", flush=True)
    multi_quant = run_multi_quant_sweep()
    print("Running gather_qmm sweep...", flush=True)
    gather_qmm = run_gather_qmm_sweep()
    print("Running second-architecture sweep...", flush=True)
    second_arch = run_second_arch_sweep()

    out = {
        "device": dev,
        "mlx_version": mx.__version__,
        "mlx_batch_invariant": os.environ.get("MLX_BATCH_INVARIANT", "0"),
        "hardware_limitation": (
            "qmm_nax (Apple M5+ Neural Accelerator path) could not be executed on "
            f"{dev.get('device_name', 'Apple M4')} ({dev.get('architecture', 'applegpu_g16g')}) "
            "hardware and requires M5 CI verification."
        ),
        "multi_quant": multi_quant,
        "gather_qmm": gather_qmm,
        "second_architecture": second_arch,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"Wrote {OUT_PATH}")
    print("multi_quant:", {k: (v.get("worst_max_abs_diff"), v.get("all_bitwise_equal")) for k, v in multi_quant.items()})
    print("gather_qmm:", {k: (v.get("worst_max_abs_diff"), v.get("all_bitwise_equal"), v.get("failed_m")) for k, v in gather_qmm.items()})
    print("second_arch:", {k: (v.get("worst_max_abs_diff"), v.get("all_bitwise_equal"), v.get("failed_m")) for k, v in second_arch.items()})


if __name__ == "__main__":
    main()
