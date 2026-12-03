# Batch-Invariant Patch Walkthrough

This document walks through every changed block in the MLX batch-invariant patch (`mlx_batch_invariant_v3.patch` on top of the M2/M3 base in `mlx-batch-invariant`) and the companion `vllm-metal` overlay patch (`vllm_metal_batch_invariant.patch`), followed by concise technical answers to five key design questions.

---

## 1. MLX Patch (`mlx-batch-invariant` vs `v0.32.4` + `mlx_batch_invariant_v3.patch`)

Note: `mlx_batch_invariant_v3.patch` (152 lines) captures the Milestone P1 NAX-guard delta applied on top of commit `382f115` (which holds the M1–M3 changes from `mlx_batch_invariant.patch` and `mlx_batch_invariant_v2.patch`). Both layers are documented below.

### 1.1 `mlx/utils.h` (Base M1–M3)
- **Lines 272–278**: Adds `env::batch_invariant_enabled()`, caching `std::getenv("MLX_BATCH_INVARIANT") == "1"` in a function-local `static bool`.

### 1.2 `mlx/backend/metal/device.cpp` (`mlx_batch_invariant_v3.patch:1-14`)
- **Lines 979–984 (`is_nax_available()`)**: Returns `false` immediately when `env::batch_invariant_enabled()` is `true`. Because `scaled_dot_product_attention.cpp` (`412, 436, 964, 1436, 1445`) and `gated_delta_update.cpp` (`18, 24`) gate NAX dispatch on `metal::is_nax_available()`, this disables NAX across those kernels by construction.

### 1.3 `mlx/backend/metal/kernels/quantized.h` (Base M2)
- **Lines 1338–1342 (`qmm_t_impl`) & Lines 2044–2047 (`affine_qmm_t`)**: Parameterizes `WM` and `WN` as template parameters (defaulting to `WM = 2, WN = 2`) instead of hardcoding `constexpr int WM = 2; constexpr int WN = 2;`, allowing `qmm()` to instantiate `BM=8, BN=64, BK=32, WM=1, WN=4` for `M <= 8`.

### 1.4 `mlx/backend/metal/quantized.cpp`
- **`qmm_nax` (`mlx_batch_invariant_v3.patch:105-113`, `quantized.cpp:851`)**: Removed the unreachable `!env::batch_invariant_enabled()` check on `bm = (transpose && M <= 32) ? 32 : 64;` now that `qmm_nax` is never entered under `MLX_BATCH_INVARIANT=1`.
- **`qmm` (`mlx_batch_invariant_v3.patch:118-123`, `quantized.cpp:1076`, plus Base M2 `quantized.cpp:1102-1169`)**:
  - Guards `has_nax_kernel` with `!env::batch_invariant_enabled()`.
  - Sets `use_narrow_m = env::batch_invariant_enabled() && transpose && mode == "affine" && M <= 8`, selecting `bm = 8, bn = 64, wm = 1, wn = 4` (`aligned = N % bn == 0`, kernel name suffix `_bm8_bn64_wm1_wn4`) while keeping `bk = 32`.
- **`gather_qmm` (`mlx_batch_invariant_v3.patch:127-133`, `quantized.cpp:1327`) & `gather_qmm_rhs` (`mlx_batch_invariant_v3.patch:137-142`, `quantized.cpp:1723`)**: Both NAX dispatch branches are explicitly guarded with `!env::batch_invariant_enabled() && metal::is_nax_available()`.
- **`QuantizedMatmul::eval_gpu` (Base M1, `mlx_batch_invariant.patch:247-256`)**: Skips `dispatch_qmv` (`env::batch_invariant_enabled() || M >= vector_limit`) and skips `qmm_splitk` (`!env::batch_invariant_enabled() && transpose_ && B == 1`).
- **`GatherQMM::eval_gpu` (Base M3, `mlx_batch_invariant_v2.patch:131-143`)**: Disables `gather_qmm_rhs` (`!env::batch_invariant_enabled()`) and forces `gather_qmm` (`env::batch_invariant_enabled() || M >= vector_limit`).
- **`GatherQQMM::eval_gpu` (`mlx_batch_invariant_v3.patch:144-152`, `quantized.cpp:2259-2266`, plus Base M3)**: Guards the `K % 64` vs `K % 32` NAX alignment check with `!env::batch_invariant_enabled() && metal::is_nax_available()`, disables `gather_qmm_rhs` (`!env::batch_invariant_enabled()`), and forces `gather_qmm` (`env::batch_invariant_enabled() || M >= get_qmv_batch_limit(K, N, d)`).

### 1.5 `mlx/backend/metal/matmul.cpp`
- **`GEMM_TPARAM_MACRO` (`mlx_batch_invariant.patch:9-26`)**: Under `env::batch_invariant_enabled()` on large (`devc == 'd'`) devices, pins `bm/bn/bk/wm/wn` to fixed constants (`64/32/32/2/2` for `!transpose_a && transpose_b`, `64/64/16/1/2` otherwise) instead of switching on `batch_size_out * M * N >= 1ul << 20` and `2 * max(M, N) > K`.
- **`steel_matmul_regular_axpby_nax` & `steel_gemm_splitk_axpby_nax` (`mlx_batch_invariant_v3.patch:19-70`)**: Removed the unreachable `env::batch_invariant_enabled()` conditionals inside the NAX kernels because `steel_matmul_axpby` no longer enters NAX paths when `MLX_BATCH_INVARIANT=1`.
- **`steel_matmul_regular_axpby` (Base M1, `mlx_batch_invariant.patch:76-78`, `matmul.cpp:431`)**: Forces `align_M = false` when `env::batch_invariant_enabled()`.
- **`steel_matmul_axpby` (`mlx_batch_invariant_v3.patch:75-81`, `matmul.cpp:981`, plus Base M1 `matmul.cpp:991-1072`)**: Guards `use_nax`, SIMD `steel_gemm_splitk_axpby`, `steel_gemm_thin_nax`, and `steel_gemm_splitk_axpby_nax` with `!env::batch_invariant_enabled()`.
- **`Matmul::eval_gpu`, `AddMM::eval_gpu`, `BlockMaskedMM::eval_gpu` (Base M1, `mlx_batch_invariant.patch:129-207`)**: Disables `M == 1` batch-into-`M` collapse in `check_transpose`, `dot_product` (`M == 1 && N == 1`), `gemv_wide`, and `gemv`/`gemv_axbpy` (`min(M, N) == 1`) under `env::batch_invariant_enabled()`.
- **`gather_mm` (Base M1, `mlx_batch_invariant.patch:214-216`)**: Forces `align_M = false` under `env::batch_invariant_enabled()`.
- **`GatherMM::eval_gpu` (`mlx_batch_invariant_v3.patch:85-90`, `matmul.cpp:2986`)**: Guards `gather_mm_rhs_nax` with `!env::batch_invariant_enabled() && metal::is_nax_available()`.
- **`segmented_mm` (`mlx_batch_invariant_v3.patch:95-100`, `matmul.cpp:3065`, plus Base M1)**: Guards `use_nax` with `!env::batch_invariant_enabled()` and forces `align_M = false`.

---

## 2. `vllm-metal` Overlay Patch (`vllm_metal_batch_invariant.patch`)

- **`vllm_metal/__init__.py` (lines 9–15, 25)**: Adds `_apply_batch_invariant_defaults()` so setting `VLLM_BATCH_INVARIANT=1` automatically sets `os.environ["MLX_BATCH_INVARIANT"] = "1"` at import and `_register()` time.
- **`vllm_metal/envs.py` (lines 135, 198–201)**: Registers `VLLM_BATCH_INVARIANT` (`bool`, default `False`).
- **`vllm_metal/attention/impls/sdpa.py` (`sdpa_forward`, lines 1138–1260)**:
  - Defines `_decode_batch_invariant(...)`, which passes `gqa_disabled=True` (when `capabilities["gqa_disable"]` is set) and, when `n_dec > 1 and max_dec_len >= 512`, loops per sequence (`num_decode_requests=1, num_decode_tokens=1`) and concatenates outputs.
  - When `envs.VLLM_BATCH_INVARIANT` is set on a mixed prefill+decode batch (`0 < num_decode < len(ctx.context_lens)` and `q_3d.shape[0] > len(ctx.context_lens)`), splits decode rows (`[:num_decode]`) through `_decode_batch_invariant` and prefill rows (`[num_decode:]`) through `paged_attention_primitive` separately.
  - When `envs.VLLM_BATCH_INVARIANT` is set on a pure decode batch (`num_decode == ctx.num_decode_tokens == len(ctx.context_lens) == q_3d.shape[0]`), routes directly through `_decode_batch_invariant`.

---

## 3. Key Technical Questions

### Q1. Why does `align_M = false` ensure identical reduction order across `M`?
In `mlx/backend/metal/kernels/steel/gemm/kernels/steel_gemm_fused.h` (lines 172–225; similarly in `steel_gemm_gather.h` and `steel_gemm_segmented.h`), `align_M` is a Metal function constant (`function_constant(200)`) normally set to `(M % bm) == 0`. When `align_M && align_N` is true, Steel enters the `MNK aligned` fast-path (`load_unsafe()` over full `BM` rows). When `align_M` is `false`, Steel always enters the `MN unaligned` `gemm_loop` (`load_safe(short2(BK, tgp_bm))`), which zero-pads out-of-bounds `M` rows in threadgroup memory and runs the exact same `BK`-stepped `BlockMMA` loop regardless of whether `M` is a multiple of `BM`.

### Q2. Why was `BM = 8, BN = 64, BK = 32, WM = 1, WN = 4` chosen over `BM = 16`, `BM = 32`, or `WN = 2`?
Apple Silicon's `simdgroup_matrix` hardware instruction operates on `8x8` MMA tiles:
- **vs. `BM = 32` (Cycle 0 baseline: `BM=32, BN=32, WM=2, WN=2`)**: For `M <= 8`, `WM = 2` wastes 50% of simdgroups on zero-padded rows `16..31`, and `BN = 32` launches twice as many threadgroups. Cycle 0 measured `M=1` at `44.66` tok/s (`lm_head`: `9.324ms`).
- **vs. `BM = 16`**: `BM = 8, WM = 1` is the minimum height matching a single `8`-row `8x8` MMA tile with zero dead simdgroups; `BM = 16` would pad rows `8..15` with zeros for `M <= 8`. Keeping `BK = 32` preserves the exact `qmm_t` K-reduction order (`0.0` bitwise invariance).
- **Cycle 1 (`BM=8, BN=64, BK=32, WM=1, WN=4`, 128 threads/TG)**: Improved `M=1` to `57.21` tok/s (`+28.1%`), `B=4` to `217.79` (`+26.9%`), `B=8` to `416.97` (`+24.5%`), and cut `lm_head` to `4.203ms` (`-54.9%`).
- **vs. Cycle 2 (`BN=32, WM=1, WN=2` for `N<=4096`; `BN=128, WM=1, WN=4` for `N>4096` + `uint32_t` loads)**: Regressed `M=1` to `52.86` tok/s (`-7.6%`) and `lm_head` GPU-only latency from `3.930ms` to `5.848ms` (`+48.8%`); reverted.
- **vs. Cycle 3 (`BM=8, BN=64, WM=1, WN=2`, 64 threads/TG)**: Regressed `M=1` to `47.97` tok/s (`-16.2%`), `B=4` to `176.94` (`-18.8%`), `B=8` to `313.69` (`-24.8%`), and `lm_head` GPU-only latency to `4.421ms`; reverted.

### Q3. Why can't `qmv` trivially match `qmm_t` bit-for-bit?
`qmv` (`qmv_impl`, `qmv_fast_impl`, `qmv_quad_impl` in `mlx/backend/metal/kernels/quantized.h`) computes dot products using per-thread scalar/vector accumulations followed by `simd_sum` butterfly reductions across lanes along `K`. `qmm_t` (`qmm_t_impl` in `quantized.h:1370-1425`) stages `BM x BK` (`BK = 32`) tiles in threadgroup memory and accumulates via `8x8` `simdgroup_multiply_accumulate` (`BlockMMA`) in `BK = 32` chunks. Because FP16/BF16 addition is non-associative, differing reduction trees yield 1-ULP differences.

### Q4. Why did `GatherQMM` / `GatherQQMM` diverge at `M <= 17`, and how does the pin fix it?
In `mlx/backend/metal/quantized.cpp`, `GatherQMM::eval_gpu` (`2031-2041`) and `GatherQQMM::eval_gpu` (`2258-2289`) dispatched `M < vector_limit` (where `vector_limit = get_qmv_batch_limit(K, N, d)`, up to `17` on M4) to `gather_qmv`/`gather_qvm`, and dispatched `M == 1 && B >= 16 && right_sorted_ && B / E >= 4` to `gather_qmm_rhs`, while larger `M` used `gather_qmm`. This produced `0.0078125` (bf16) / `0.0009765625` (fp16) divergence at `M <= 17`. Guarding `gather_qmm_rhs` with `!env::batch_invariant_enabled()` and forcing `gather_qmm` via `env::batch_invariant_enabled() || M >= ...` pins all `M` to the same `gather_qmm` reduction order (`6/6` configs `0.0` across `M = 1..256`).

### Q5. Why did `vllm-metal` `select_paged_attention_route` split `conc=1` vs `conc>=2`?
In `vllm_metal/metal/paged_attention.cpp:737-785`, when a mixed prefill+decode batch has `0 < num_decode < len(ctx.context_lens)` and `decode_work < kMixedDecodeMinWork`, `select_paged_attention_route` sets `split_mixed_batch = false` and routes decode rows through the prefill kernel (`PagedAttentionRoute::Tiled` / `NaxSplit` / `NaxUnsplit`) instead of `PagedAttentionRoute::PerToken` (`pagedattention.metal`), introducing a `3.05e-5` 1-ULP difference at `pa_L1_out` that cascades to `0.3999` at `final_norm`. Additionally, for pure decode at `max_seq_len >= 512`, `gqa_decode_plan_for_lengths` (`paged_attention.cpp:197`) and `should_split_decode` (`paged_attention_kernels.h:326`) depend on `num_seqs` / `total_q_tokens`. `vllm_metal_batch_invariant.patch` (`sdpa.py:1138-1260`) splits decode rows out of mixed batches, sets `gqa_disabled=True`, and loops per-sequence when `n_dec > 1 and max_dec_len >= 512`, eliminating all `conc = 1` vs `conc >= 2` decode divergence (`0/32`).
