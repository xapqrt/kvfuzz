# MLX v0.32.4 Metal Dispatch Audit (Batch-/Sequence-Length-Dependent Branches)

- **MLX Tag / Commit**: `v0.32.4` (`36969c094354086e15d2a327a9c50feb20b9cf11`)
- **Sandbox Repo**: `/Users/xapqrt/.gemini/antigravity/scratch/mlx-batch-invariant`

---

## 1. `mlx/backend/metal/quantized.cpp`

### 1.1 `get_qmv_batch_limit(int D, int O, metal::Device& d)` (lines 89–147)
Returns the `M` threshold (`vector_limit`) switching from vector-matrix (`dispatch_qmv`) to matrix-matrix (`qmm` / `qmm_splitk` / `gather_qmm`):
- `arch_gen >= 17 && arch_size != 'd'`: `33` (`D<=2048 && O<=2048`), `25` (`D<=4096 && O<=4096`), `13` (otherwise)
- `arch_gen >= 15 && arch_size != 'd'`: `13` (`D<=2048 && O<=2048`), `15` (`D<=4096 && O<=4096`), `13` (otherwise)
- `arch_gen >= 13 && arch_size == 'd'`: `32`, `18`, `12`
- `arch_gen >= 13` (other): `14`, `10`, `7` (`arch_gen == 13 && arch_size == 's'`) or `6`
- `arch_gen < 13 && arch_size == 'd'`: `32`, `18`, `12`
- `arch_gen < 13` (other): `18`, `12`, `10`

### 1.2 `QuantizedMatmul::eval_gpu` (lines 1884–1978)
- **Line 1906**: `int vector_limit = transpose_ ? get_qmv_batch_limit(K, N, d) : 4;`
- **Line 1909**: `if (M >= vector_limit)`:
  - **Line 1912**: `if (transpose_ && B == 1)` -> `qmm_splitk(...)` (lines 1913–1915)
  - Otherwise -> `qmm(...)` (lines 1917–1931)
- **Line 1936**: `if (transpose_)` (when `M < vector_limit`) -> `dispatch_qmv(...)` (lines 1937–1951)
- **Line 1956**: `if (!transpose_)` -> `if (K < 1024)` -> `qvm(...)`, else `qvm_split_k(...)` (lines 1956–1976).

### 1.3 `dispatch_qmv` (lines 1840–1882)
- **Lines 1856–1860**: `if ((K == 128 || (K == 64 && bits >= 2)) && is_power_of_2(bits) && !global_scale)` -> `qmv_quad(...)` (kernel `<mode>_qmv_quad_<type>_gs_<gs>_b_<b>_d_<K>_batch_<0|1>`, `B > 1` specialization at line 444).
- **Lines 1864–1867**: `if (M >= 2 && use_qmv_wide(mode, d) && !global_scale)` -> `qmv_wide(...)`, where `use_qmv_wide` (lines 546–548) is `mode != "affine" || d.get_architecture_gen() >= 15`.
  - Inside `qmv_wide` (lines 552–633):
    - **Lines 569–570**: `int n_tiles = (M + 4) / 5; int vecs_per_tg = (M + n_tiles - 1) / n_tiles;` (`vecs_per_tg` is baked into the kernel name `<mode>_qmv_wide_<type>_gs_<gs>_b_<b>_nv_<vecs_per_tg>_kl_<k_lanes>_batch_<0|1>` at lines 591–603, and `batched = B > 1` at line 578).
- **Lines 1868–1881**: Fallback -> `qmv(...)` (lines 465–543):
  - **Line 488**: `bool fast = (K % qmv_fast_k_alignment(bits) == 0);` (selects `qmv_fast` vs `qmv`).
  - **Line 492**: `use_narrow_qmv = fast && N >= 4096 && d.get_architecture_gen() == 17 && d.get_architecture().back() == 's' && mode == "nvfp4"` (`results_per_simdgroup = 2` vs `4`).
  - **Line 507**: `B > 1 ? "_batch_1" : "_batch_0"`.

### 1.4 `qmm_splitk` (lines 1166–1278)
- **Lines 1181–1197**:
  - `bm = 32, bn = 32; n_tiles = (N + 31) / 32; m_tiles = (M + 31) / 32; current_tgs = n_tiles * m_tiles;`
  - `int split_k = std::max(1, 512 / current_tgs);` -> `split_k` directly depends on `M` (via `m_tiles`)!
  - `k_align = group_size > 32 ? group_size : 32; split_k = std::min(split_k, K / k_align);` decremented until `K % (split_k * k_align) == 0`.
- **Line 1198–1215**: `if (split_k <= 1)` -> falls back to `qmm(...)` (no split-K).
- **Lines 1236–1246**: Otherwise dispatches `<mode>_qmm_t_splitk_<type>_gs_<gs>_b_<b>_alN_<true|false>` followed by `steel_gemm_splitk_accum_<out>_<intermediate>` (lines 1267–1277).

### 1.5 `qmm` and `qmm_nax` (lines 832–943, 1056–1164)
- **Lines 1076–1097 (`qmm`)**:
  - `has_nax_kernel = metal::is_nax_available() && (transpose || mode == "affine")`
  - `nax_aligned = (K % 64 == 0) && (transpose || N % 64 == 0)`
  - If `has_nax_kernel && nax_aligned && (env::enable_tf32() || x.dtype() != float32)` -> `qmm_nax(...)`.
  - Otherwise dispatches `<mode>_qmm_t_` or `<mode>_qmm_n_` with `bm=32, bn=32`, `aligned = N % 32 == 0`, `batched = B > 1`.
- **Line 854 (`qmm_nax`)**:
  - `int bm = (transpose && M <= 32) ? 32 : 64;` -> `M <= 32` selects `bm32` vs `bm64` in kernel `<mode>_qmm_t_nax_<type>_gs_<gs>_b_<b>_bm<bm>_bn64_bk64_wm2_wn2_alN_<true|false>_batch_<0|1>`.
  - Note: `qmm_n_nax` always uses `bm = 64`.

### 1.6 `GatherQMM::eval_gpu`, `QQMatmul::eval_gpu`, `GatherQQMM::eval_gpu`
- **`GatherQMM::eval_gpu` (lines 1980–2094)**:
  - **Line 2005**: `vector_limit = transpose_ ? get_qmv_batch_limit(K, N, d) : 4;`
  - **Line 2012**: `if (M == 1 && B >= 16 && right_sorted_ == true && B / E >= 4)` -> `gather_qmm_rhs(...)`
  - **Line 2034**: `if (M >= vector_limit)` -> `gather_qmm(...)` (routes to `gather_qmm_nax` at line 1298 if `is_nax_available() && transpose && K % 64 == 0 && (enable_tf32 || dtype != float32)`).
  - **Line 2056**: `if (transpose_)` -> `gather_qmv(...)`, else `gather_qvm(...)`.
- **`QQMatmul::eval_gpu` (lines 2096–2173)**:
  - **Lines 2138–2140**: `if (has_global_scales && w_quantized && non_batched && x.dtype() == bfloat16 && K % 32 == 0 && M >= get_qmv_batch_limit(K, N, d))` -> `qmm(...)`, else `dispatch_qmv(...)`.
- **`GatherQQMM::eval_gpu` (lines 2175–2296)**:
  - **Line 2233**: `if (use_matrix_kernels && M == 1 && B >= 16 && right_sorted_)` (`B / E >= 4`) -> `gather_qmm_rhs(...)`
  - **Line 2257**: `if (use_matrix_kernels && M >= get_qmv_batch_limit(K, N, d))` -> `gather_qmm(...)`, else `gather_qmv(...)`.

---

## 2. `mlx/backend/metal/matmul.cpp`

### 2.1 `Matmul::eval_gpu` (lines 1553–1689) and `AddMM::eval_gpu` (lines 1695–1855)
- **Batch-into-`M` collapse**:
  - `Matmul::eval_gpu` (lines 1595–1604) & `AddMM::eval_gpu` (lines 1762–1773) & `steel_matmul_axpby` (lines 925–936, 944–953): If `batch_size_out > 1 && !a_transposed && batch_shape.size() == 1 && ... && B_batch_stride.back() == 0`, sets `M *= batch_shape.back(); batch_size_out = 1;`.
- **Dot-product specialization (`Matmul::eval_gpu` lines 1609–1619)**:
  - `if (M == 1 && N == 1 && batch_size_out == 1 && a.flags().row_contiguous && b.flags().row_contiguous && a.dtype() != complex64)` -> `dot_product(...)` (`dot_product_<type>_it32_tg512_sg16` + `all_reduce_dispatch`).
- **Wide GEMV specialization (`Matmul::eval_gpu` lines 1622–1644; `AddMM::eval_gpu` lines 1780–1802)**:
  - `if (!a_transposed && b_transposed && gemv_wide(...))`
  - Inside `gemv_wide_config` (lines 1401–1456):
    - Requires `d.get_architecture_gen() >= 15`, `M > 1`, `N > 1`, `K % 4 == 0`, `float16`/`bfloat16`, vec4 alignment.
    - **Lines 1441–1444**: `int passes = (M + 4) / 5; if (passes > 3) return std::nullopt;` -> active only for `2 <= M <= 15`!
    - **Line 1453**: `bool full_simd = passes == 1 || N <= 64;` (i.e. `M <= 5` gives `k_lanes = 32`, `6 <= M <= 15` gives `k_lanes = 16` for `N > 64`).
    - **Line 1455**: `vecs_per_tg = (M + passes - 1) / passes` -> kernel `gemv_wide_<type>_nv<vecs_per_tg>_kl<k_lanes>`.
- **GEMV (`std::min(M, N) == 1`)**:
  - `Matmul::eval_gpu` (lines 1647–1666) -> `gemv(...)`.
  - `AddMM::eval_gpu` (lines 1805–1828) -> `gemv_axbpy(...)`.
- **Steel GEMM**:
  - `Matmul::eval_gpu` (line 1671) -> `steel_matmul(...)` (which calls `steel_matmul_axpby<false>`).
  - `AddMM::eval_gpu` (line 1833) -> `steel_matmul_axpby(...)`.

### 2.2 `steel_matmul_axpby` (lines 891–1140)
- **Line 964**: `use_nax = metal::is_nax_available() && !issubdtype(a.dtype(), complexfloating) && (env::enable_tf32() || a.dtype() != float32)`.
- **Line 968**: `min_tmn_threshold = (devc == 's' || devc == 'd') ? 2048 : 1024;`
- **Case 1 — SIMD Split-K (lines 972–992)**:
  - `if (!use_nax && batch_size_out == 1 && (_tm * _tn) <= min_tmn_threshold && _tk >= 8 && K >= std::max(M, N))` where `_tm = (M + 15) / 16`, `_tn = (N + 15) / 16`, `_tk = K / 16` -> `steel_gemm_splitk_axpby(...)`:
    - Inside `steel_gemm_splitk_axpby` (lines 540–552): `bm = M < 40 ? 16 : 32`, `bn = N < 40 ? 16 : 32`, `bk = 16`, `split_k_partitions = std::min(std::max(2, next_power_of_2(_tk / (_tm * _tn))), 32)` (depends on `M` via `_tm` and `bm`), `align_M = M % bm == 0` (line 564).
- **Case 2 — Thin NAX (lines 995–1047)**:
  - `if (use_nax && batch_size_out == 1 && !transpose_a && (N <= 64 || (M <= 64 && transpose_b)) && out.dtype() != float32 && (transpose_b || int64_t(K) * ldb <= INT_MAX))` -> `steel_gemm_thin_nax_n<t|n>_<type>_um2_un2_sm1_sn<sn>_ks<ks>` where `sn = M < 2048 ? 1 : 2; ks = 4 / sn;` (line 998), `align_M = M % 32 == 0` (line 1005).
- **Case 3 — NAX Split-K (lines 1050–1071)**:
  - `if (use_nax && batch_size_out == 1 && (K >= 3 * std::max(M, N) || (std::max(M, N) <= 1024 && K > 2 * std::max(M, N))))` -> `steel_gemm_splitk_axpby_nax(...)`:
    - Inside `steel_gemm_splitk_axpby_nax` (lines 702–744): `bm, bn, bk, wm, wn` depend on `devc == 'd'` (`M <= 2048 && N <= 2048`, `N > M`), and `(M + N) / 2 < 512 || K <= 4096` (lines 728–732).
- **Case 4 — Regular Steel GEMM (lines 1087–1139)**:
  - If `use_nax` -> `steel_matmul_regular_axpby_nax` (lines 179–357):
    - **Line 213**: `if (devc == 's' || devc == 'c')` -> `bk = (K >= 8192 && K > (M + N)) ? 64 : 256` (depends on `M + N`!).
    - **Line 218**: `else if (devc == 'd')` -> `if (N > M)` swaps `(bm=128, bn=64, wm=4, wn=2)` vs `(bm=64, bn=128, wm=2, wn=4)`.
    - **Line 250**: `align_M = (M % bm) == 0` (function constant 200).
    - **Lines 296–301**: `swizzle_log = tm <= 3 ? 0 : 1` (or `2` for `'s'`/`'c'`, `(M > N) ? 0 : 2` for `'d'`).
  - Else -> `steel_matmul_regular_axpby` (lines 360–513):
    - **Line 392**: `GEMM_TPARAM_MACRO(devc)` (lines 91–172): for `devc == 'd'`, `(size_t)batch_size_out * M * N >= 1ul << 20` and `2 * std::max(M, N) > K` switch `bm, bn, bk, wm, wn`.
    - **Line 411**: `align_M = (M % bm) == 0` (function constant 200).

---

## 3. `mlx/backend/metal/normalization.cpp` & `mlx/backend/metal/softmax.cpp`

- **`RMSNorm::eval_gpu`** (`normalization.cpp` lines 17–93):
  - **Batch-invariant**: Kernel selection (`"rms" + (axis_size > RMS_LOOPED_LIMIT ? "_looped" : "") + type_to_name(out)`, lines 58–62) and `threadgroup_size` (lines 68–81) depend **strictly on `axis_size` (`D`)**. `n_rows` (`M * batch_size`) only scales `grid_dims.x = n_rows * threadgroup_size` (1 threadgroup per row).
- **`LayerNorm::eval_gpu`** (`normalization.cpp` lines 219–306):
  - **Batch-invariant**: Same pattern — `looped_limit = 6656` (line 260), kernel and `threadgroup_size` depend **strictly on `axis_size` (`D`)**; `n_rows` only scales `grid_dims`.
- **`Softmax::eval_gpu`** (`softmax.cpp` lines 15–85):
  - **Batch-invariant**: `SOFTMAX_LOOPED_LIMIT = 4096` (line 13). Kernel (`"looped_"` vs `"block_"` at line 53) and `threadgroup_size` (lines 64–77) depend **strictly on `axis_size` (`D`)**. `n_rows` only scales `grid_dims.x = n_rows * threadgroup_size`.
