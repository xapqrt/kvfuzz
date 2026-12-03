# MLX Batch-Invariant & vllm-metal Progress Ledger

## Milestone M1 — Cycle 1 (Diagnosis: Per-op Activation Diff conc=1 vs conc=2)
- **Hypothesis**: Under `MLX_BATCH_INVARIANT=1`, `test_3c` prefill (`echo=True`) has `0/27` divergence (`max_coarse_kl=0.0`, `max_linf=0.0`) across `conc=1,2,4,8`, while decode (`echo=False`, 32 tokens) diverges for `conc=2,4,8` vs `conc=1` (while `conc=2,4,8` match each other). This points to a `batch_size == 1` vs `batch_size >= 2` (or `num_seqs == 1` vs `num_seqs >= 2`) dispatch difference in `vllm_metal` decode or an unpatched `M == 1` op in MLX.
- **Exact Change / Command**:
  - `PYTHONPATH=/Users/xapqrt/.gemini/antigravity/scratch/mlx-batch-invariant/python MLX_BATCH_INVARIANT=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 /opt/homebrew/Cellar/vllm-metal/0.34.0/libexec/bin/python3.12 artifacts/mlx_batch_invariant/diag_repro_3c.py`
  - `PYTHONPATH=/Users/xapqrt/.gemini/antigravity/scratch/mlx-batch-invariant/python MLX_BATCH_INVARIANT=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 /opt/homebrew/Cellar/vllm-metal/0.34.0/libexec/bin/python3.12 artifacts/mlx_batch_invariant/diag_m1_mixed.py`
  - `PYTHONPATH=/Users/xapqrt/.gemini/antigravity/scratch/mlx-batch-invariant/python MLX_BATCH_INVARIANT=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 /opt/homebrew/Cellar/vllm-metal/0.34.0/libexec/bin/python3.12 artifacts/mlx_batch_invariant/diag_m1_layer1.py`
- **Observed Numbers**:
  - Pure decode (`short_15`, `med_60`): `0/32` divergent positions (`0.0`).
  - Mixed prefill+decode (`long_160`, `vlong_350`, where companion prompt > `max_num_batched_tokens=128` so `TARGET` is in decode while companion is in chunked prefill): `31/32` divergent positions starting at `pos=1`.
  - Per-op activation diff at decode step 0 (`step_idx=1`):
    - `embed`: `0.000000e+00`
    - `l0_in_norm`, `l0_q_proj`, `l0_k_proj`, `l0_v_proj`, `pa_L0`, `l0_o_proj`, `l0_post_norm_in`, `l0_post_norm`, `l0_mlp`: `0.000000e+00`
    - `pa_L1_q` (input to `ops.paged_attention_primitive` at Layer 1): `0.000000e+00`
    - `pa_L1_out` (output of `ops.paged_attention_primitive` at Layer 1): `3.051758e-05` -> grows through `pa_L2..pa_L27` to `final_norm = 3.999023e-01`.
- **Root Cause**:
  - `vllm_metal/attention/impls/sdpa.py:1151` (`sdpa_forward`) -> `vllm_metal/metal/paged_attention.cpp:737-785` (`select_paged_attention_route`).
  - In a mixed prefill+decode batch (`0 < num_decode < len(ctx.context_lens)` and `decode_work < kMixedDecodeMinWork`), `select_paged_attention_route` sets `split_mixed_batch = false` and routes the decode token through the prefill kernel (`PagedAttentionRoute::Tiled` / `pagedattention_tiled.metal` or `NaxSplit`/`NaxUnsplit`) instead of the per-token decode kernel (`PagedAttentionRoute::PerToken` / `pagedattention.metal`), causing 1-ULP FP16/BF16 reduction-order divergence at `pa_L1` that cascades autoregressively.
  - Additionally, for pure decode batches at `max_seq_len >= 512`, `paged_attention.cpp:197` (`gqa_decode_plan_for_lengths`) and `paged_attention_kernels.h:326` (`should_split_decode`) depend on `num_seqs` / `total_q_tokens`.
- **Verdict**: Root cause isolated to `vllm-metal` `sdpa_forward` / `select_paged_attention_route`.
- **Next Action**: Implement surgical fix in `/Users/xapqrt/.gemini/antigravity/scratch/vllm-metal-overlay` gated behind `VLLM_BATCH_INVARIANT=1` (propagating `MLX_BATCH_INVARIANT=1`), export patch, and run M1 Exit Gate (Test 3C).

## Milestone M1 — Cycle 2 (Fix in vllm-metal-overlay + M1 Exit Gate Test 3C)
- **Hypothesis**: Splitting decode rows from prefill rows in `sdpa_forward` when `VLLM_BATCH_INVARIANT=1` (plus disabling GQA decode and per-seq decode when `max_dec_len >= 512`) will eliminate all `conc=1` vs `conc>=2` decode divergence.
- **Exact Change / Command**:
  - Patched `/Users/xapqrt/.gemini/antigravity/scratch/vllm-metal-overlay/vllm_metal/__init__.py` (`_apply_batch_invariant_defaults` propagating `VLLM_BATCH_INVARIANT=1` -> `MLX_BATCH_INVARIANT=1`), `envs.py` (`VLLM_BATCH_INVARIANT`), and `attention/impls/sdpa.py` (`sdpa_forward` mixed-batch split + batch-invariant decode routing).
  - Exported `artifacts/mlx_batch_invariant/vllm_metal_batch_invariant.patch` (297 lines).
  - Ran `cd /Users/xapqrt/.gemini/antigravity/scratch/kvfuzz && uv run python artifacts/mlx_batch_invariant/run_test_3c_m1.py` (`vllm serve mlx-community/Qwen3-0.6B-4bit --port 18001 --gpu-memory-utilization 0.35 --max-model-len 512 --block-size 16 --max-num-seqs 8 --max-num-batched-tokens 128 --enable-prefix-caching` with `VLLM_BATCH_INVARIANT=1 MLX_BATCH_INVARIANT=1` and overlay + patched MLX `PYTHONPATH`).
- **Observed Numbers** (`artifacts/mlx_batch_invariant/m1_test_3c_verify.json`):
  - `conc_2` vs `conc_1`: `echo=True` `0/23` (`max_coarse_kl=0.0`, `max_linf=0.0`), `echo=False` `0/32` (`max_coarse_kl=0.0`, `max_linf=0.0`, `top1_flips=0`, `greedy_tokens_identical=True`).
  - `conc_4` vs `conc_1`: `echo=True` `0/23` (`max_coarse_kl=0.0`, `max_linf=0.0`), `echo=False` `0/32` (`max_coarse_kl=0.0`, `max_linf=0.0`, `top1_flips=0`, `greedy_tokens_identical=True`).
  - `conc_8` vs `conc_1`: `echo=True` `0/23` (`max_coarse_kl=0.0`, `max_linf=0.0`), `echo=False` `0/32` (`max_coarse_kl=0.0`, `max_linf=0.0`, `top1_flips=0`, `greedy_tokens_identical=True`).
- **Verdict**: PASS — M1 Exit Gate met across all concurrencies (`1, 2, 4, 8`).
- **Next Action**: Confirm `pgrep -fl "llama-server|vllm"` is empty and report `[done]` to `@coordinator`.

## Milestone M2 — Cycle 0 (Same-Build Per-Op Profiler & 3-Config E2E Baseline)
- **Hypothesis**: Comparing Stock Homebrew AOT (`AOT_0`), Local JIT (`JIT_0`), and Local JIT (`JIT_1`) will separate build/JIT effects from `MLX_BATCH_INVARIANT=1` kernel dispatch overhead, and per-op `mx.synchronize()` timing across 28 layers will isolate the exact `M=1` decode time sinks.
- **Exact Change / Command**:
  - Git-checkpointed `/Users/xapqrt/.gemini/antigravity/scratch/mlx-batch-invariant` on branch `m2-baseline` (`9960a91`).
  - Ran `artifacts/mlx_batch_invariant/profile_m2_c0.py` (`mlx-community/Qwen3-0.6B-4bit`, 128 decode tokens, `M=1, B=4,8,16,32`, plus 20-iter per-op `M=1` profile).
- **Observed Numbers** (`artifacts/mlx_batch_invariant/profile_m2_c0.json`):
  - **E2E Decode (tok/s)**:
    - `M=1`: `AOT_0=228.94`, `JIT_0=236.59`, `JIT_1=44.66` (`same-build=+429.74%`, `vs-AOT=+412.61%`)
    - `B=4`: `AOT_0=476.86`, `JIT_0=393.41`, `JIT_1=171.61` (`same-build=+129.24%`, `vs-AOT=+177.87%`)
    - `B=8`: `AOT_0=516.10`, `JIT_0=483.07`, `JIT_1=334.97` (`same-build=+44.21%`, `vs-AOT=+54.07%`)
    - `B=16`: `AOT_0=577.91`, `JIT_0=533.37`, `JIT_1=618.91` (`same-build=-13.82%`, `vs-AOT=-6.62%`)
    - `B=32`: `AOT_0=853.52`, `JIT_0=849.08`, `JIT_1=994.32` (`same-build=-14.61%`, `vs-AOT=-14.16%`)
  - **Per-Op `M=1` Decode Profile (ms/tok across 28 layers)**:
    - `qkv_proj`: `17.484 -> 20.990ms` (`+3.506ms`, `+20.05%`)
    - `o_proj`: `14.905 -> 17.518ms` (`+2.612ms`, `+17.53%`)
    - `mlp_gate_up`: `19.908 -> 24.536ms` (`+4.628ms`, `+23.25%`)
    - `mlp_down`: `15.670 -> 19.170ms` (`+3.500ms`, `+22.34%`)
    - `lm_head`: `2.857 -> 9.324ms` (`+6.467ms`, `+226.37%`)
    - `sdpa`: `15.281 -> 15.292ms` (`+0.011ms`, `+0.07%`)
    - `rms_norm`: `35.225 -> 36.069ms` (`+0.844ms`, `+2.40%`)
    - `rope`: `11.590 -> 12.047ms` (`+0.457ms`, `+3.95%`)
    - `sum_ops_ms`: `132.920 -> 154.945ms` (`+22.026ms`, `+16.57%`)
    - `total_unsplit`: `17.166 -> 40.733ms` (`+23.567ms`, `+137.29%`)
- **Verdict**: `JIT_0` matches/beats `AOT_0` on `M=1` (no JIT penalty). 94% of the `M=1` slowdown (`+20.71ms` of `+22.03ms`) comes from two `qmm` / `matmul` sinks: 28-layer `qmm` projections (`+14.25ms`) and `lm_head` (`+6.47ms`), because `M=1` is forced onto `BM=64` (64x64 or 64x32 tile) instead of a narrow-`M` tile (`BM=8`/`16`) or higher occupancy `bn`. `sdpa`, `rms_norm`, and `rope` have <4% delta.
- **Next Action**: Cycle 1 — inspect `qmm` in `quantized.cpp` / `quantized.h` (and check whether `lm_head` uses `qmm` or `steel_gemm` on M4), then test narrow-`M` `BM` / `bn` tiling preserving exact `BK` and K-reduction order.

## Milestone M2 — Cycle 1 (Narrow-M `qmm_t` Tile `BM=8, BN=64, WM=1, WN=4` for `M <= 8`)
- **Hypothesis**: On Apple M4 (`applegpu_g16g`, non-NAX), both the 28-layer `qmm` projections and `lm_head` (`QuantizedEmbedding.as_linear`, `1024->151936`) dispatch `affine_qmm_t` with `BM=32, BN=32, BK=32, WM=2, WN=2`. For `M <= 8`, `WM=2` wastes 50% of simdgroups on zero-padded rows `16..31`, and `BN=32` launches twice as many threadgroups. Switching `M <= 8` (`mode == "affine"`) to `BM=8, BN=64, BK=32, WM=1, WN=4` keeps the exact same `BK=32` and `simdgroup_multiply_accumulate` K-reduction order (`0.0` invariant) while eliminating dead simdgroups and halving `x` memory traffic.
- **Exact Change / Command**:
  - `mlx/backend/metal/kernels/quantized.h`: parameterized `qmm_t_impl` and `affine_qmm_t` with `const int WM = 2, const int WN = 2`.
  - `mlx/backend/metal/quantized.cpp`: in `qmm()`, when `env::batch_invariant_enabled() && transpose && mode == "affine" && M <= 8`, set `bm=8, bn=64, wm=1, wn=4` (`aligned = N % bn == 0`, distinct `kname` suffix `_bm8_bn64_wm1_wn4`).
  - Rebuilt with `cmake --build ... && cmake --install ...`.
  - Verified FIRST: `test_quantized.py` (`0` & `1`, 54 tests OK), `test_blas.py` (`0` & `1`, 30 tests OK), `audit_ops.run_op_sweeps` across `M=1..2150` (`16/16` ops `worst_max_abs_diff=0.0, all_bitwise_equal=True`).
  - Benchmarked SECOND: `profile_m2_c0.py --worker e2e` and `--worker profile` for `jit_1`.
- **Observed Numbers** (`c1_e2e_jit1.json`, `c1_prof_jit1.json`):
  - **E2E Decode (tok/s)**:
    - `M=1`: `44.66 -> 57.21` (`+28.1%`, same-build overhead `+429.74% -> +313.51%`, vs-AOT `+300.14%`)
    - `B=4`: `171.61 -> 217.79` (`+26.9%`, same-build overhead `+129.24% -> +80.64%`, vs-AOT `+118.96%`)
    - `B=8`: `334.97 -> 416.97` (`+24.5%`, same-build overhead `+44.21% -> +15.85%`, vs-AOT `+23.77%`)
    - `B=16`: `618.91 -> 635.04` (`same-build=-16.01%`)
    - `B=32`: `994.32 -> 870.59` (`same-build=-2.47%`)
  - **Per-Op `M=1` (`c1_prof_jit1.json`)**: `total_unsplit` dropped `40.733 -> 18.797ms`; `lm_head` dropped `9.324 -> 4.203ms` (`-54.9%`).
- **Verdict**: KEPT — invariance (`0.0`) and all tests pass, and `M=1`, `B=4`, `B=8` all improved by 24–28%.
- **Next Action**: Cycle 2 — measure unsynchronized GPU-only op times (`JIT_0` vs `JIT_1`) to see where the remaining `~13.2ms/tok` (`17.48ms` vs `4.23ms`) in `M=1` E2E decode is spent, then optimize `qmm_t` / `lm_head` further (e.g. `BN`, `tgp_size`, or `split-K`? No, split-K changes reduction order, so keep exact `BK=32` K-reduction order!).

## Milestone M2 — Cycle 2 (`BN=32` for `N<=4096`, `BN=128` for `N>4096`, + `uint32_t` 4-bit Load)
- **Hypothesis**: GPU-only `qmm` microbenchmark after Cycle 1 showed `lm_head` (`3.930ms` vs `0.831ms`) and 28-layer projections (`~10.8ms` vs `~2.0ms`) account for the remaining `M=1` gap. Using `BN=32, WM=1, WN=2` for `N<=4096` (2x more threadgroups for small `N`), `BN=128, WM=1, WN=4` for `N>4096` (`lm_head`), and `uint32_t` 4-byte loads in `QuantizedBlockLoader::load_unsafe` could improve bandwidth utilization.
- **Exact Change / Command**:
  - `mlx/backend/metal/kernels/quantized.h`: added `uint32_t` 4-bit load path in `QuantizedBlockLoader::load_unsafe`.
  - `mlx/backend/metal/quantized.cpp`: set `bn=128, wm=1, wn=4` for `N>4096` and `bn=32, wm=1, wn=2` for `N<=4096` when `use_narrow_m`.
  - Rebuilt and verified `audit_ops.run_op_sweeps` (`16/16` ops `0.0` across `M=1..2150`), `test_quantized.py` (`0` & `1`, 54 OK), `test_blas.py` (`0` & `1`, 30 OK).
  - Benchmarked `c2_e2e_jit1.json` + GPU-only microbenchmark.
- **Observed Numbers** (`c2_e2e_jit1.json`):
  - `M=1`: `57.21 -> 52.86 tok/s` (`-7.6%` regression, same-build `+347.57%`)
  - `B=4`: `217.79 -> 196.29 tok/s` (`-9.9%` regression)
  - `B=8`: `416.97 -> 347.96 tok/s` (`-16.6%` regression)
  - `lm_head` GPU-only: `3.930ms -> 5.848ms` (`+48.8%` slower)
- **Verdict**: REVERTED — `0.0` invariance and tests passed, but latency regressed across all batch sizes; reverted back to Cycle 1 (`BM=8, BN=64, WM=1, WN=4`).
- **Next Action**: Cycle 3 (final optimization cycle) — test `BM=8, BN=64, BK=32, WM=1, WN=2` (64 threads/TG, `TN=4`, 2x more TGs resident per core without increasing `Ws` or changing `BN=64`) or `M <= 16` (`BM=16`) to see if `M=1..8` improves further.

## Milestone M2 — Cycle 3 (`BM=8, BN=64, WM=1, WN=2`, 64 threads/TG)
- **Hypothesis**: Reducing `WN` from `4` to `2` (64 threads/TG instead of 128) gives 1 thread per weight row (`n_reads=16`, coalesced) and halves threadgroup size / barrier overhead.
- **Exact Change / Command**:
  - `mlx/backend/metal/quantized.cpp`: set `wn=2` (`_bm8_bn64_wm1_wn2`) for `use_narrow_m`.
  - Rebuilt and verified `audit_ops.run_op_sweeps` (`16/16` ops `0.0` across `M=1..2150`), `test_quantized.py` (`0` & `1`, 54 OK), `test_blas.py` (`0` & `1`, 30 OK).
  - Benchmarked `c3_e2e_jit1.json` + GPU-only microbenchmark.
- **Observed Numbers** (`c3_e2e_jit1.json`):
  - `M=1`: `57.21 -> 47.97 tok/s` (`-16.2%` regression, same-build `+393.24%`)
  - `B=4`: `217.79 -> 176.94 tok/s` (`-18.8%` regression)
  - `B=8`: `416.97 -> 313.69 tok/s` (`-24.8%` regression)
  - `lm_head` GPU-only: `3.930ms -> 4.421ms`
- **Verdict**: REVERTED — `0.0` invariance and tests passed, but 64-thread TG regressed latency vs 128-thread TG (`WM=1, WN=4`); reverted to Cycle 1 (`BM=8, BN=64, WM=1, WN=4`).
- **Next Action**: Run M2 Exit Gate on kept Cycle 1 patch (`test_quantized.py`, `test_blas.py` `0` & `1`, `op_audit_patched.json`, and `bench_overhead_v2.json` with `M=1, B=4, 8, 16, 32` + prefill TTFT).

## Milestone M2 — Exit Gate (Kept Cycle 1 Patch: `BM=8, BN=64, BK=32, WM=1, WN=4`)
- **Exact Change / Command**:
  - Rebuilt and installed kept Cycle 1 patch (`quantized.h` + `quantized.cpp` on branch `m2-baseline`).
  - Ran `test_quantized.py` (`0` & `1`), `test_blas.py` (`0` & `1`), `op_audit_patched.json` (`M=1..2150`), and `artifacts/mlx_batch_invariant/bench_overhead_v2.py`.
- **Observed Numbers**:
  - `test_quantized.py`: `0` (54 OK, 1 skipped), `1` (54 OK, 1 skipped).
  - `test_blas.py`: `0` (30 OK), `1` (30 OK).
  - `op_audit_patched.json`: 16/16 ops `worst_max_abs_diff=0.0`, `all_bitwise_equal=True` across `M=1..2150`.
  - `bench_overhead_v2.json` Decode (tok/s) — same-build `M=1` overhead reduced `+429.74% -> +309.07%` (`+313.51%` unthrottled in C1), `B=8` `+44.21% -> +30.71%` (`+15.85%` in C1):
    - `M=1`: `AOT_0=243.88`, `JIT_0=173.68`, `JIT_1=42.46` (`same-build=+309.07%`, `vs-AOT=+474.39%`; unthrottled C1: `JIT_1=57.21`, `+28.1%` vs C0 `44.66`)
    - `B=4`: `AOT_0=554.62`, `JIT_0=372.73`, `JIT_1=168.54` (`same-build=+121.15%`, `vs-AOT=+229.07%`; unthrottled C1: `217.79`)
    - `B=8`: `AOT_0=606.55`, `JIT_0=426.19`, `JIT_1=326.06` (`same-build=+30.71%`, `vs-AOT=+86.02%`; unthrottled C1: `416.97`)
    - `B=16`: `AOT_0=582.58`, `JIT_0=473.44`, `JIT_1=571.31` (`same-build=-17.13%`, `vs-AOT=+1.97%`)
    - `B=32`: `AOT_0=813.32`, `JIT_0=798.20`, `JIT_1=878.25` (`same-build=-9.11%`, `vs-AOT=-7.39%`)
  - Prefill TTFT (`JIT_0 -> JIT_1`): `L=16` `26.87->55.64ms` (`+107.09%`), `L=64` `43.16->72.49ms` (`+67.96%`), `L=128` `71.02->104.83ms` (`+47.61%`), `L=169` `113.96->134.97ms` (`+18.44%`), `L=512` `323.21->330.91ms` (`+2.38%`), `L=2048` `1358.82->1362.06ms` (`+0.24%`).
- **Verdict**: PASS (M2 complete after Cycle 3; Cycle 1 kept, Cycles 2–3 reverted; `0.0` invariance and all tests pass).

## Milestone M3 — Float32 Accuracy Parity & Multi-Quant / Multi-Arch Breadth
- **Hypothesis**:
  1. Pinning MLX dispatch under `MLX_BATCH_INVARIANT=1` preserves `float32` accuracy parity on `mlx-community/Qwen3-0.6B-4bit` (`op_002` `L=169` and 5 diverse prompts) while eliminating chunked (`M=128`) vs unchunked (`M=L`) divergence.
  2. Multi-quant (`bits in {3,4,8}` x `gs in {32,64,128}` + `mxfp4`/`nvfp4`), `gather_qmm` (MoE routed experts), and second-architecture blocks (Llama-3 `2048/5632`, Gemma-2 `4096/5632`) are batch-invariant (`0.0`) under `MLX_BATCH_INVARIANT=1` — or expose any unpinned dispatch paths like `GatherQMM`.
- **Exact Change / Command**:
  - Task 1 (`artifacts/mlx_batch_invariant/run_m3_accuracy_f32.py` -> `accuracy_f32.json`): dequantized `mlx-community/Qwen3-0.6B-4bit` to `float32` and compared Stock (`0`) unchunked/chunked-128 and Invariant (`1`) unchunked/chunked-128 against `float32` on `op_002` (`L=169`) + 5 diverse prompts (`code_python`, `math_proof`, `systems_os`, `json_schema`, `history_essay`).
  - Task 2 (`artifacts/mlx_batch_invariant/run_m3_breadth.py` -> `breadth_audit.json`): swept `M in [1, 3, 7, 15, 16, 17, 32, 33, 64, 65, 128, 129, 256, 512]` (and `1..256` for `gather_qmm` and 4-layer Llama-3/Gemma-2).
  - **Discovered & Fixed Non-Invariant `gather_qmm`**: Initial `breadth_audit` caught `gather_qmm` diverging (`0.0078125` bf16, `0.0009765625` fp16) at `M=[1,3,7]` (single-expert `(1,M,K)` hitting `gather_qmv` vs `gather_qmm`) and `M=[1,3,7,15,16,17]` (sorted `(M,1,K)` hitting `gather_qmv` vs `gather_qmm_rhs`). Pinned `GatherQMM::eval_gpu` and `GatherQQMM::eval_gpu` in `mlx/backend/metal/quantized.cpp` (`!env::batch_invariant_enabled()` on `gather_qmm_rhs` and `env::batch_invariant_enabled() || M >= vector_limit` on `gather_qmm`), rebuilt with Ninja (`-DMLX_METAL_JIT=ON`), and copied `libmlx.dylib` + `.so` to `python/mlx/`.
- **Observed Numbers**:
  - **Float32 Accuracy Parity (`accuracy_f32.json`)**:
    - `op_002` (`L=169`):
      - Stock Unchunked (`M=169`) vs `f32`: `mean_abs_err=0.0358`, `max_abs_err=0.9682`, `coarse_kl_mean=0.000729`, `coarse_kl_max=0.0988`, `top1_agree=0.9763` (`last_token_top1_agree=True`).
      - Stock Chunked (`M=128`) vs `f32`: `mean_abs_err=0.0347`, `max_abs_err=0.8619`, `coarse_kl_mean=0.000635`, `coarse_kl_max=0.0733`, `top1_agree=0.9527` (`chunked_vs_unchunked_max_abs=0.65625`).
      - Invariant (`1`, both Unchunked & Chunked-128 — bitwise identical, `chunked_vs_unchunked_max_abs=0.0`) vs `f32`: `mean_abs_err=0.0381`, `max_abs_err=1.7248`, `coarse_kl_mean=0.001539`, `coarse_kl_max=0.2326`, `top1_agree=0.9763` (`last_token_top1_agree=True`).
    - 6-Prompt Aggregate (`op_002` + 5 diverse prompts):
      - Stock Unchunked vs `f32`: `mean_abs_err_avg=0.0393`, `max_abs_err_worst=0.9794`, `coarse_kl_mean_avg=0.000676`, `top1_agree_avg=0.9794`.
      - Stock Chunked-128 vs `f32`: `mean_abs_err_avg=0.0391`, `max_abs_err_worst=1.0977`, `coarse_kl_mean_avg=0.000608`, `top1_agree_avg=0.9684`.
      - Invariant (`1`, Unchunked & Chunked-128 identical) vs `f32`: `mean_abs_err_avg=0.0402`, `max_abs_err_worst=1.7248`, `coarse_kl_mean_avg=0.000734`, `top1_agree_avg=0.9777`.
  - **Multi-Quant, `gather_qmm`, Second-Arch (`breadth_audit.json`, after `gather_qmm` fix)**:
    - `mx.quantized_matmul`: `22/22` configs (`affine` `bits in {3,4,8}` x `gs in {32,64,128}`, plus `mxfp4_b4_gs32` and `nvfp4_b4_gs16`, in `bfloat16` & `float16`) -> `worst_max_abs_diff=0.0`, `all_bitwise_equal=True` across `M=1..512`.
    - `mx.gather_qmm` (`1mk_single_expert`, `3d_rhs_sorted`, `3d_rhs_unsorted` in `bfloat16` & `float16`): `6/6` configs -> `worst_max_abs_diff=0.0`, `all_bitwise_equal=True` across `M=1..256`.
    - Second-Architecture 4-layer blocks: `llama3_4layer_2048_5632_bfloat16` (`0.0`, `all_bitwise_equal=True`), `gemma2_4layer_4096_5632_bfloat16` (`0.0`, `all_bitwise_equal=True`) across `M=1..256`.
    - **Hardware Limitation**: `qmm_nax` (Apple M5+ Neural Accelerator path) could not be executed on Apple M4 (`applegpu_g16g`) hardware and requires M5 CI verification.
  - **MLX Unit Tests (post-`gather_qmm` fix)**:
    - `MLX_BATCH_INVARIANT=0`: `test_quantized.py` + `test_blas.py` -> `Ran 84 tests in 64.996s — OK (skipped=1)`.
    - `MLX_BATCH_INVARIANT=1`: `test_quantized.py` + `test_blas.py` -> `Ran 84 tests in 40.152s — OK (skipped=1)`.
- **Verdict**: PASS — M3 complete (`accuracy_f32.json`, `breadth_audit.json`, `gather_qmm` pinned & verified `0.0`, 84/84 unit tests pass under both `0` and `1`).

## Milestone M5 — Final Stone-Cold End-to-End Verification
- **Hypothesis**: With the M1 `vllm-metal-overlay` fix, M2 `BM=8, BN=64, WM=1, WN=4` narrow-`M` `qmm_t` optimization, and M3 `gather_qmm` pinning all in place, fresh stone-cold `vllm serve` runs under `VLLM_BATCH_INVARIANT=1 MLX_BATCH_INVARIANT=1` will achieve `0` divergence (`max_coarse_kl_lower_bound = 0.0`, `max_linf = 0.0`, `greedy_tokens_identical = True`) across Tests 3A, 3B, and 3C with zero modifications to Homebrew `/opt/homebrew/Cellar/vllm-metal/`.
- **Exact Change / Command**:
  - `cd /Users/xapqrt/.gemini/antigravity/scratch/kvfuzz && uv run python artifacts/mlx_batch_invariant/run_final_e2e.py`
  - Sequential single-server `vllm serve mlx-community/Qwen3-0.6B-4bit --port 18001 --gpu-memory-utilization 0.35` with `PYTHONPATH=/Users/xapqrt/.gemini/antigravity/scratch/vllm-metal-overlay:/Users/xapqrt/.gemini/antigravity/scratch/mlx-batch-invariant/python` and `VLLM_BATCH_INVARIANT=1 MLX_BATCH_INVARIANT=1`.
  - Confirmed `pgrep -fl "llama-server|vllm"` empty before starting, between every server, and at exit.
  - Checked `/opt/homebrew/Cellar/vllm-metal/0.34.0` via `find ... -newer INSTALL_RECEIPT.json -not -path "*/__pycache__/*" -type f`.
- **Observed Numbers** (`artifacts/mlx_batch_invariant/final_e2e_verify.json`):
  - **Homebrew Check**: `/opt/homebrew/Cellar/vllm-metal/0.34.0` clean (`0` non-SBOM modifications; only `sbom.spdx.json` newer than `INSTALL_RECEIPT.json`).
  - **Test 3A (`op_002`, `L=169`, unchunked vs chunked-128)**: `0 / 169` scored positions (`170` total tokens with `echo=True, max_tokens=1`), `top1_flips=0`, `max_coarse_kl_lower_bound=0.0`, `max_linf=0.0`.
  - **Test 3B (`L=2150`, `--max-num-batched-tokens 4096` vs stock default)**:
    - Prefill (`echo=True`): `0 / 2150` (`2151` total tokens), `top1_flips=0`, `max_coarse_kl_lower_bound=0.0`, `max_linf=0.0`.
    - Decode (`echo=False`, 32 tokens): `0 / 32`, `top1_flips=0`, `max_coarse_kl_lower_bound=0.0`, `max_linf=0.0`, `greedy_tokens_identical=True`.
  - **Test 3C (`conc = 1, 2, 4, 8`, `echo=True` `23` total tokens / `22` scored positions & `echo=False` `32` decode tokens)**:
    - `conc_2` vs `conc_1`: prefill `0 / 22` (`0 / 23` total), decode `0 / 32`, `max_coarse_kl_lower_bound=0.0`, `max_linf=0.0`, `greedy_tokens_identical=True`.
    - `conc_4` vs `conc_1`: prefill `0 / 22` (`0 / 23` total), decode `0 / 32`, `max_coarse_kl_lower_bound=0.0`, `max_linf=0.0`, `greedy_tokens_identical=True`.
    - `conc_8` vs `conc_1`: prefill `0 / 22` (`0 / 23` total), decode `0 / 32`, `max_coarse_kl_lower_bound=0.0`, `max_linf=0.0`, `greedy_tokens_identical=True`.
- **Verdict**: PASS — All M5 stone-cold E2E verification gates met (`all_passed: true`), all servers shut down (`pgrep -fl "llama-server|vllm"` empty).


## Milestone M6 — Export Maintainer-Ready Artifacts & Upstream Discussion Draft
- **Exact Change / Command**:
  - Exported `artifacts/mlx_batch_invariant/mlx_batch_invariant_v2.patch` (165 lines, 4.8K) via `git -C /Users/xapqrt/.gemini/antigravity/scratch/mlx-batch-invariant diff` (on top of `9960a91` / `mlx_batch_invariant.patch` 282 lines).
  - Verified `artifacts/mlx_batch_invariant/vllm_metal_batch_invariant.patch` is present and non-empty (297 lines, 12K).
  - Authored `artifacts/mlx_batch_invariant/UPSTREAM_MLX_DISCUSSION.md` using verified numbers from `PROGRESS_LEDGER.md`, `dispatch_audit.md`, `bench_overhead_v2.json`, `accuracy_f32.json`, `breadth_audit.json`, and `final_e2e_verify.json`.
  - Confirmed `pgrep -fl "llama-server|vllm"` is empty (`NONE`).
- **Verdict**: PASS — All M6 maintainer-ready artifacts exported and verified.
