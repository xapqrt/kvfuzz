# Batch-Invariant Metal Dispatch in MLX (`v0.32.4`)

We are offering a scoped PR against `ml-explore/mlx` (addressing `ml-explore/mlx#4819`) that adds an opt-in `MLX_BATCH_INVARIANT=1` Metal dispatch mode with zero bit divergence across `M=1..2150` on Apple M4 and NAX-guarded fallback on M5+. Before opening the PR, we want maintainer alignment on two design choices: the public API surface (env var vs. runtime toggle/context manager) and the small-`M` `qmm_t` kernel strategy (`BM=8, BN=64, BK=32, WM=1, WN=4` vs. a dedicated `M=1..8` kernel).

## Motivation

In batched LLM serving (such as `vllm-metal`), enabling chunked prefill or varying request concurrency changes the `M` dimension across forward passes and causes token-level non-determinism under greedy decoding. On `mlx-community/Qwen3-0.6B-4bit`, comparing unchunked prefill (`L=169`) against chunked prefill (`max_num_batched_tokens=128`) produced `0.65625` max logit L-inf difference (`1.1875` on `math_proof`), flipping greedy tokens.

Per-op bisection traced the root cause to `M`-dependent kernel dispatch in MLX's Metal backend: as `M` crosses `get_qmv_batch_limit()`, `qmm_splitk`, and `steel_matmul_axpby` thresholds, MLX switches between `qmv`, `qmm_splitk`, and `qmm` (and different tile/reduction orders), introducing 1-ULP FP16/BF16 differences that compound across layers.

### Prior Art

- Awni Hannun's September 2025 MLX reproduction of Thinking Machines' batch-nondeterminism result.
- `ml-explore/mlx#4819` (open issue requesting an opt-in `quantized_matmul` mode where a batched row matches `M=1`).
- Related determinism and shape-invariance reports: `ml-explore/mlx#3953`, `ml-explore/mlx#3480`, `ml-explore/mlx#3856`, and `ml-explore/mlx-lm#1017`.

## Metal Dispatch Audit (`v0.32.4`)

| Component / File | `M`- or Batch-Dependent Branch | Batch-Invariant Behavior (`MLX_BATCH_INVARIANT=1`) |
| --- | --- | --- |
| `device.cpp` (`is_nax_available`) | Enables NAX kernels on M5+ GPUs (`qmm_nax`, `gather_qmm_nax`, `steel_*_nax`, `sdpa`, `gated_delta_update`). | Returns `false` when `MLX_BATCH_INVARIANT=1`, routing M5+ to the verified non-NAX Steel path. |
| `quantized.cpp` (`QuantizedMatmul::eval_gpu`, `qmm`) | `M < get_qmv_batch_limit(K,N,d)` selects `dispatch_qmv`; `B == 1` selects `qmm_splitk`; `qmm_nax` switches `bm=32` vs `64` at `M <= 32`. | Always route through non-NAX `qmm` (skipping `dispatch_qmv` and `qmm_splitk`). For `M <= 8` (`transpose && mode == "affine"`), use `BM=8, BN=64, BK=32, WM=1, WN=4` to preserve exact `BK=32` K-reduction order without dead simdgroups. |
| `quantized.cpp` (`GatherQMM::eval_gpu`, `GatherQQMM::eval_gpu`) | `M == 1 && B >= 16 && right_sorted_ && B / E >= 4` routes to `gather_qmm_rhs`; `M < vector_limit` routes to `gather_qmv` / `gather_qvm` (diverged `0.0078125` bf16 / `0.0009765625` fp16 at `M <= 17`). | Disable `gather_qmm_rhs` and `gather_qmm_nax`; force non-NAX `gather_qmm` regardless of `M`. |
| `matmul.cpp` (`Matmul::eval_gpu`, `AddMM::eval_gpu`, `BlockMaskedMM::eval_gpu`, `steel_matmul_axpby`, `GatherMM::eval_gpu`, `segmented_mm`) | Batch-into-`M` collapse (`M == 1`), `dot_product` (`M=1, N=1`), `gemv_wide`, `gemv` (`min(M,N) == 1`), SIMD/NAX Split-K, Thin NAX (`M <= 64`), and `align_M = (M % bm) == 0`. | Route through non-NAX `steel_matmul_axpby` with fixed tile/swizzle parameters and `align_M = false` so reduction order is independent of `M`. |
| `normalization.cpp` (`RMSNorm`, `LayerNorm`), `softmax.cpp` (`Softmax`) | Dispatch depends strictly on `axis_size` (`D`). | Already batch-invariant (no change required). |

## NAX Scope (M5+)

`MLX_BATCH_INVARIANT=1` bypasses NAX kernels (`is_nax_available()` returns `false`, and every NAX dispatch site in `quantized.cpp` and `matmul.cpp` is explicitly guarded with `!env::batch_invariant_enabled()`) and falls back to the verified non-NAX Steel path. This makes M5+ correct by construction under `MLX_BATCH_INVARIANT=1`, leaving NAX-native batch-invariant acceleration as a scoped follow-up.

## Verification Results

All op-level, multi-quant, unit-test, and end-to-end checks were run on Apple M4 (`applegpu_g16g`, macOS) with `MLX v0.32.4`:

- **Exhaustive NAX Guard Audit (`mlx/backend/metal/*.cpp`)**: `0` unguarded NAX dispatch branches remain under `MLX_BATCH_INVARIANT=1`.
- **MLX Unit Tests (`test_quantized.py` + `test_blas.py`)**: `Ran 84 tests ... OK (skipped=1)` (`0` failed) under both `MLX_BATCH_INVARIANT=0` and `MLX_BATCH_INVARIANT=1`.
- **Core Op Sweep (`op_audit_p1.json`)**: `16/16` ops produced `max_abs_diff = 0.0` and `bitwise_equal = True` across `M = 1..2150`.
- **Multi-Quant, MoE, and Multi-Architecture Sweeps (`breadth_audit_p1.json`)**:
  - `22/22` `mx.quantized_matmul` configs (`affine` `bits in {3, 4, 8}` x `gs in {32, 64, 128}`, `mxfp4` `gs=32`, `nvfp4` `gs=16` in `bfloat16` and `float16`): `worst_max_abs_diff = 0.0`, `all_bitwise_equal = True`.
  - `6/6` `mx.gather_qmm` configs (`1mk_single_expert`, `3d_rhs_sorted`, `3d_rhs_unsorted` in `bfloat16` and `float16`): `worst_max_abs_diff = 0.0`, `all_bitwise_equal = True`.
  - `2/2` 4-layer transformer blocks (`llama3_4layer_2048_5632_bfloat16`, `gemma2_4layer_4096_5632_bfloat16`): `worst_max_abs_diff = 0.0`, `all_bitwise_equal = True`.
- **Accuracy vs. Dequantized Float32 (`accuracy_f32.json`)**: No measurable accuracy difference vs. dequantized float32 across 6 prompts (top-1 agreement ~97.8% for both stock unchunked and invariant mode; chunked-128 vs unchunked max abs diff drops from 1.1875 to 0.0).
- **Motivating Caller E2E (`vllm-metal`, `final_e2e_verify.json`)**: With `MLX_BATCH_INVARIANT=1` and a separate `vllm-metal` attention-routing patch (`VLLM_BATCH_INVARIANT=1`, keeping `vllm-metal` out of this MLX PR), `mlx-community/Qwen3-0.6B-4bit` achieved `0` divergent positions and `0.0` max logit L-inf diff across unchunked vs. chunked-128 prefill (`L=169`), long-context prefill+decode (`L=2150`), and concurrency sweeps (`conc=1, 2, 4, 8`).

## Thermally Controlled Performance (`bench_interleaved.json`)

Measured on `mlx-community/Qwen3-0.6B-4bit` with 5 rotated rounds per workload (`AOT_0`: Stock Homebrew MLX `0`; `JIT_0`: Local JIT `0`; `JIT_1`: Local JIT with P1 NAX-guard patch `1`), clean subprocesses, `20s`/`40s` cooldowns, and `pmset -g therm` verified clean throughout (`No thermal warning level has been recorded`; worst `IQR/median = 0.0715`). Values are `median (IQR)`.

Because `M=1` routes through `qmm_t` instead of `qmv`, `M=1` decode throughput drops by ~48%. For this reason, `MLX_BATCH_INVARIANT=1` is strictly an opt-in mode (mirroring vLLM's `VLLM_BATCH_INVARIANT=1`), leaving the default `MLX_BATCH_INVARIANT=0` fast path untouched (`JIT_0` vs `AOT_0` is within `-0.06%` to `+2.25%`). At `B >= 8`, `JIT_1` matches or beats both `JIT_0` and `AOT_0`.

### Decode Throughput (`tok/s`, `median (IQR)`)

| Batch | `AOT_0` (`tok/s`) | `JIT_0` (`tok/s`) | `JIT_1` (`tok/s`) | `JIT_1` vs `JIT_0` | `JIT_1` vs `AOT_0` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `M=1` (128 tok) | 237.75 (1.23) | 241.70 (10.44) | 125.47 (1.00) | -48.09% | -47.23% |
| `B=4` (128 tok) | 547.60 (4.62) | 552.55 (4.49) | 455.08 (2.33) | -17.64% | -16.90% |
| `B=8` (128 tok) | 608.57 (5.32) | 611.17 (11.92) | 847.47 (3.23) | +38.66% | +39.26% |
| `B=16` (64 tok) | 704.10 (7.39) | 707.44 (11.69) | 736.52 (11.80) | +4.11% | +4.60% |
| `B=32` (64 tok) | 1045.23 (1.19) | 1044.64 (0.81) | 1171.83 (0.93) | +12.18% | +12.11% |

### Prefill TTFT (`ms`, `median (IQR)`)

| Prompt Length (`L`) | `AOT_0` (`ms`) | `JIT_0` (`ms`) | `JIT_1` (`ms`) | `JIT_1` vs `JIT_0` | `JIT_1` vs `AOT_0` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `L=16` | 27.33 (0.16) | 27.67 (0.55) | 34.25 (0.46) | +23.80% | +25.33% |
| `L=64` | 42.43 (0.30) | 43.39 (2.12) | 47.06 (0.50) | +8.47% | +10.91% |
| `L=128` | 67.73 (1.51) | 67.62 (0.08) | 73.42 (0.99) | +8.57% | +8.39% |
| `L=169` | 91.94 (2.76) | 93.86 (0.75) | 101.05 (0.92) | +7.66% | +9.90% |
| `L=512` | 221.00 (12.61) | 220.59 (7.86) | 226.99 (16.23) | +2.90% | +2.71% |
| `L=2048` | 946.98 (9.20) | 957.29 (0.59) | 959.19 (10.09) | +0.20% | +1.29% |

## Design Questions for MLX Maintainers

1. **API surface**: Should batch-invariant dispatch be exposed as an environment variable (`MLX_BATCH_INVARIANT=1`), a runtime Python/C++ toggle (e.g., `mx.set_batch_invariant(True)` / scoped context manager), or both?
2. **Small-`M` `qmm_t` kernel strategy**: Switching `M <= 8` (`affine`, `transpose`) to `BM=8, BN=64, BK=32, WM=1, WN=4` preserves exact `BK=32` K-reduction order and improves `M=1` throughput over `BM=32`, while `M=1` remains ~48% slower than `qmv`. Should the PR keep this narrow `BM` specialization in `qmm_t` for simplicity, or add a dedicated `M=1..8` kernel whose per-`BK=32` reduction tree matches `qmm_t` bitwise?
