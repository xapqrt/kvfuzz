# MLX Batch-Invariant Phase 2 Progress Ledger

## Milestone P1 — Make M5+ NAX Correct by Construction & Re-Verify (Attempt 1)
- **Hypothesis / Action**:
  - Guarding `metal::is_nax_available()` in `mlx/backend/metal/device.cpp` (`if (env::batch_invariant_enabled()) return false;`) plus explicitly guarding every NAX dispatch site in `mlx/backend/metal/quantized.cpp` and `mlx/backend/metal/matmul.cpp` with `!env::batch_invariant_enabled()` makes Apple M5+ NAX dispatch impossible under `MLX_BATCH_INVARIANT=1` by construction, routing cleanly to the verified non-NAX `qmm` / `gather_qmm` / `steel_matmul_axpby` / `gather_mm` / `segmented_mm` paths (as well as `sdpa` and `gated_delta_update` via `is_nax_available()`).
  - Git-checkpointed `/Users/xapqrt/.gemini/antigravity/scratch/mlx-batch-invariant` on branch `p1-nax` (`382f115`) before editing C++.
  - Edited:
    - `mlx/backend/metal/device.cpp`: `is_nax_available()` returns `false` immediately when `env::batch_invariant_enabled()` is `true`.
    - `mlx/backend/metal/quantized.cpp`: guarded `qmm` -> `qmm_nax` (`has_nax_kernel`), `gather_qmm` -> `gather_qmm_nax`, `gather_qmm_rhs` -> `gather_qmm_rhs_nax`, and `GatherQQMM::eval_gpu` (`K % 64` vs `32` check) with `!env::batch_invariant_enabled()`; removed redundant `env::batch_invariant_enabled()` `bm` pinning inside `qmm_nax`.
    - `mlx/backend/metal/matmul.cpp`: guarded `steel_matmul_axpby` (`use_nax`, covering `steel_gemm_thin_nax`, `steel_gemm_splitk_axpby_nax`, and `steel_matmul_regular_axpby_nax`), `GatherMM::eval_gpu` (`gather_mm_rhs_nax`), and `segmented_mm` (`use_nax` -> `steel_gemm_segmented_nax`) with `!env::batch_invariant_enabled()`; removed unreachable `env::batch_invariant_enabled()` branches inside `steel_matmul_regular_axpby_nax` and `steel_gemm_splitk_axpby_nax`.
  - Rebuilt MLX via Ninja (`build/temp.macosx-27.0-arm64-cpython-312/mlx.core`) and updated `python/mlx/lib/libmlx.dylib` + `python/mlx/core.cpython-312-darwin.so`.
  - Exported diff to `artifacts/mlx_batch_invariant/mlx_batch_invariant_v3.patch` (152 lines).
- **Observed Numbers**:
  - **Exhaustive NAX Grep Audit (`mlx/backend/metal/*.cpp`)**: `0` unguarded NAX dispatch branches under `MLX_BATCH_INVARIANT=1`:
    - `device.cpp:982`: `is_nax_available()` returns `false` when `env::batch_invariant_enabled()`.
    - `quantized.cpp:1076` (`qmm_nax`), `1327` (`gather_qmm_nax`), `1723` (`gather_qmm_rhs_nax`), `2262` (`GatherQQMM::eval_gpu`): all explicitly guarded with `!env::batch_invariant_enabled() && metal::is_nax_available()`.
    - `matmul.cpp:981` (`steel_matmul_axpby` -> `steel_gemm_thin_nax` / `steel_gemm_splitk_axpby_nax` / `steel_matmul_regular_axpby_nax`), `2986` (`gather_mm_rhs_nax`), `3065` (`segmented_mm` -> `steel_gemm_segmented_nax`): all explicitly guarded with `!env::batch_invariant_enabled() && metal::is_nax_available()`.
    - `scaled_dot_product_attention.cpp` (`412`, `436`, `964`, `1436`, `1445`) and `gated_delta_update.cpp` (`18`, `24`): all gated by `metal::is_nax_available()`, which returns `false` under `MLX_BATCH_INVARIANT=1`.
  - **MLX Unit Tests (`test_quantized.py` + `test_blas.py`)**:
    - `MLX_BATCH_INVARIANT=0`: `Ran 84 tests in 33.251s — OK (skipped=1)` (`0` failed).
    - `MLX_BATCH_INVARIANT=1`: `Ran 84 tests in 11.866s — OK (skipped=1)` (`0` failed).
  - **`audit_ops.py` (`MLX_BATCH_INVARIANT=1`, `op_audit_p1.json`)**: `max_abs_diff = 0.0`, `bitwise_equal = True` across all `op_sweeps`, `paged_attention_primitive`, and `mlx_lm_baseline`.
  - **`run_m3_breadth.py` (`MLX_BATCH_INVARIANT=1`, `breadth_audit_p1.json`)**:
    - `multi_quant`: `22/22` configs -> `worst_max_abs_diff = 0.0`, `all_bitwise_equal = True`.
    - `gather_qmm`: `6/6` configs -> `worst_max_abs_diff = 0.0`, `all_bitwise_equal = True`.
    - `second_architecture`: `2/2` (`llama3_4layer_2048_5632_bfloat16`, `gemma2_4layer_4096_5632_bfloat16`) -> `worst_max_abs_diff = 0.0`, `all_bitwise_equal = True`.
- **Verdict**: PASS — M5+ NAX dispatch is disabled by construction under `MLX_BATCH_INVARIANT=1`, all 84/84 unit tests pass under both `0` and `1`, and all `audit_ops` + `breadth_audit` sweeps pass with `0.0` bitwise equality.
- **Next Step**: Hand off to `@coordinator` for downstream Phase 2 milestones.


## Milestone P2A — Thermally Controlled Interleaved A/B/C Benchmarks (`bench_interleaved.py` -> `bench_interleaved.json`)
- **Methodology**:
  - Compared `AOT_0` (Stock Homebrew MLX, `MLX_BATCH_INVARIANT=0`), `JIT_0` (Local JIT `/Users/xapqrt/.gemini/antigravity/scratch/mlx-batch-invariant/python`, `MLX_BATCH_INVARIANT=0`), and `JIT_1` (Local JIT with P1 NAX-guard patch, `MLX_BATCH_INVARIANT=1`) on `mlx-community/Qwen3-0.6B-4bit`.
  - 5 rotated rounds per workload (`A,B,C`, `B,C,A`, `C,A,B`, `A,C,B`, `B,A,C`), clean subprocess per run, `WARMUP=1` excluded, `ITERS=3` per round, `20s` initial cooldown between subprocesses + `pmset -g therm` logged before every run (`No thermal warning level has been recorded` throughout).
  - Self-correcting thermal gate (`IQR/median > 0.08` OR `abs(round_5 - round_1)/median > 0.10`, max 2 retries): Retry 1 triggered for `decode_B32` and `prefill_2048` with `40s` cooldown; after retry, all 11 workloads passed (`worst IQR/median = 0.0715` on `prefill_512` `JIT_1`, `worst abs(r5-r1)/median = 0.0833` on `prefill_512` `AOT_0`).
- **Decode Throughput (`tok/s`, `median (IQR)`)**:
  - `M=1` (128 tok): `AOT_0=237.75 (1.23)` | `JIT_0=241.70 (10.44)` | `JIT_1=125.47 (1.00)` | `JIT_0 vs AOT_0: +1.66%` | `JIT_1 vs JIT_0: -48.09%` | `JIT_1 vs AOT_0: -47.23%`
  - `B=4` (128 tok): `AOT_0=547.60 (4.62)` | `JIT_0=552.55 (4.49)` | `JIT_1=455.08 (2.33)` | `JIT_0 vs AOT_0: +0.90%` | `JIT_1 vs JIT_0: -17.64%` | `JIT_1 vs AOT_0: -16.90%`
  - `B=8` (128 tok): `AOT_0=608.57 (5.32)` | `JIT_0=611.17 (11.92)` | `JIT_1=847.47 (3.23)` | `JIT_0 vs AOT_0: +0.43%` | `JIT_1 vs JIT_0: +38.66%` | `JIT_1 vs AOT_0: +39.26%`
  - `B=16` (64 tok): `AOT_0=704.10 (7.39)` | `JIT_0=707.44 (11.69)` | `JIT_1=736.52 (11.80)` | `JIT_0 vs AOT_0: +0.47%` | `JIT_1 vs JIT_0: +4.11%` | `JIT_1 vs AOT_0: +4.60%`
  - `B=32` (64 tok): `AOT_0=1045.23 (1.19)` | `JIT_0=1044.64 (0.81)` | `JIT_1=1171.83 (0.93)` | `JIT_0 vs AOT_0: -0.06%` | `JIT_1 vs JIT_0: +12.18%` | `JIT_1 vs AOT_0: +12.11%`
- **Prefill TTFT (`ms`, `median (IQR)`)**:
  - `L=16`: `AOT_0=27.33 (0.16)` | `JIT_0=27.67 (0.55)` | `JIT_1=34.25 (0.46)` | `JIT_0 vs AOT_0: +1.24%` | `JIT_1 vs JIT_0: +23.80%` | `JIT_1 vs AOT_0: +25.33%`
  - `L=64`: `AOT_0=42.43 (0.30)` | `JIT_0=43.39 (2.12)` | `JIT_1=47.06 (0.50)` | `JIT_0 vs AOT_0: +2.25%` | `JIT_1 vs JIT_0: +8.47%` | `JIT_1 vs AOT_0: +10.91%`
  - `L=128`: `AOT_0=67.73 (1.51)` | `JIT_0=67.62 (0.08)` | `JIT_1=73.42 (0.99)` | `JIT_0 vs AOT_0: -0.16%` | `JIT_1 vs JIT_0: +8.57%` | `JIT_1 vs AOT_0: +8.39%`
  - `L=169`: `AOT_0=91.94 (2.76)` | `JIT_0=93.86 (0.75)` | `JIT_1=101.05 (0.92)` | `JIT_0 vs AOT_0: +2.08%` | `JIT_1 vs JIT_0: +7.66%` | `JIT_1 vs AOT_0: +9.90%`
  - `L=512`: `AOT_0=221.00 (12.61)` | `JIT_0=220.59 (7.86)` | `JIT_1=226.99 (16.23)` | `JIT_0 vs AOT_0: -0.19%` | `JIT_1 vs JIT_0: +2.90%` | `JIT_1 vs AOT_0: +2.71%`
  - `L=2048`: `AOT_0=946.98 (9.20)` | `JIT_0=957.29 (0.59)` | `JIT_1=959.19 (10.09)` | `JIT_0 vs AOT_0: +1.09%` | `JIT_1 vs JIT_0: +0.20%` | `JIT_1 vs AOT_0: +1.29%`
- **Verdict**:
  - `JIT_0` vs `AOT_0` is consistent across all 11 workloads (`-0.06%` to `+1.66%` decode; `-0.19%` to `+2.25%` prefill).
  - `B >= 16` speedup under `JIT_1` **survives** thermally controlled interleaved benchmarking (`B=16`: `+4.11%` vs `JIT_0` / `+4.60%` vs `AOT_0`; `B=32`: `+12.18%` vs `JIT_0` / `+12.11%` vs `AOT_0`; `B=8`: `+38.66%` / `+39.26%`).

## Milestone P2B — `vllm-metal` Overlay Overhead Check (`bench_vllm_overlay.py` -> `bench_vllm_overlay.json`)
- **Setup**: `vllm serve mlx-community/Qwen3-0.6B-4bit --port 18001 --gpu-memory-utilization 0.35 --max-model-len 1024 --block-size 16 --max-num-seqs 8 --max-num-batched-tokens 128 --enable-prefix-caching` with `PYTHONPATH` pointing to `vllm-metal-overlay` + `mlx-batch-invariant/python`, `MLX_BATCH_INVARIANT=1`, comparing `VLLM_BATCH_INVARIANT=0` vs `1` (`conc=4`, `32` decode tokens, 3 measured rounds after warmup).
- **Observed Numbers**:
  - **Mixed prefill+decode (`conc=4`, mean prompt `97.0` tok, 32 decode tok)**:
    - `VLLM_BATCH_INVARIANT=0`: `0.480s` wall (`266.41 tok/s`)
    - `VLLM_BATCH_INVARIANT=1`: `0.477s` wall (`268.32 tok/s`) -> **`-0.71%` wall (`+0.72%` tok/s)**
  - **Long-context batched decode (`conc=4`, mean prompt `961.0` tok crossing `>=512`, 32 decode tok)**:
    - `VLLM_BATCH_INVARIANT=0`: `2.429s` wall (`52.69 tok/s`)
    - `VLLM_BATCH_INVARIANT=1`: `2.426s` wall (`52.76 tok/s`) -> **`-0.13%` wall (`+0.13%` tok/s)**
- **Cleanup**: Stopped `vllm` cleanly; verified `pgrep -fl "llama-server|vllm"` is empty.


## Milestone P3 — Upstream Policy/Duplicate Check, `UPSTREAM_MLX_DISCUSSION.md` Polish & `PATCH_WALKTHROUGH.md`
- **Repo Policy & AI Disclosure Rules (`/Users/xapqrt/.gemini/antigravity/scratch/mlx-batch-invariant`)**:
  - `CONTRIBUTING.md`: AI-assisted coding is permitted as a productivity tool, but contributors remain fully accountable for all submitted code, issues, PRs, and comments; AI-generated content must meet human-written standards. Feature proposals require an issue first (`"Please do not start with a pull request"`). PRs require tests (`python3 python/tests/run.py`), `pre-commit run --all`, and before/after benchmarks with reproduction scripts.
  - `.github/pull_request_template.md:1-2`: `- ☑️ I understand it is strictly prohibited to use AI to write PR description` and `- AI usage disclosure: `.
  - `.github/ISSUE_TEMPLATE/other.md:10`: `☑️ I understand it is strictly prohibited to use AI to write issues.`
  - **Actionable constraint**: Any upstream PR description, issue, or comment posted to `ml-explore/mlx` must be written by the human contributor with accurate AI usage disclosure.
- **GitHub Duplicate Check (`ml-explore/mlx`)**:
  - Commands run:
    - `gh search issues --repo ml-explore/mlx "batch invariant" --json number,title,state,url`
    - `gh search prs --repo ml-explore/mlx "batch invariant" --json number,title,state,url`
    - `gh search issues --repo ml-explore/mlx "deterministic" --state open --json number,title,state,url`
    - `gh search prs --repo ml-explore/mlx "deterministic" --state open --json number,title,state,url`
  - Results:
    - **Active matching issue**: `ml-explore/mlx#4819` (`open`, `"Quantized matmul: opt-in mode where a batched row matches M=1"`, `https://github.com/ml-explore/mlx/issues/4819`) — directly aligns with our scope; our PR can reference/address `#4819` rather than opening a duplicate issue.
    - **No active duplicate PR**: `#4279` (`"Fix/speculative shape invariance"`) is `closed`; open `"deterministic"` PRs (`#3117` CUDA radix select, `#4812` bilinear upsampling Metal kernel) are unrelated.
- **Deliverables Written**:
  - Rewrote `artifacts/mlx_batch_invariant/UPSTREAM_MLX_DISCUSSION.md` (2-sentence opening, unified max logit L-inf metric, prior art including `#4819`, `#3953`, `#3480`, `#3856`, `mlx-lm#1017`, honest float32 parity + NAX fallback framing, P2A interleaved `median (IQR)` table).
  - Created `artifacts/mlx_batch_invariant/PATCH_WALKTHROUGH.md` (block-by-block walkthrough of MLX + `vllm-metal` patches with exact file/line citations and Q1–Q5 technical answers).


## Milestone P4 — 15-Minute Exact-Zero 0.0 `kvfuzz` Stateful Stress Hunt (`vllm-metal` 0.34.0)
- **Config & Environment**:
  - `PYTHONPATH=/Users/xapqrt/.gemini/antigravity/scratch/vllm-metal-overlay:/Users/xapqrt/.gemini/antigravity/scratch/mlx-batch-invariant/python`, `VLLM_BATCH_INVARIANT=1 MLX_BATCH_INVARIANT=1`, strict single-server discipline (`<= 1` `vllm serve` at a time, Homebrew `/opt/homebrew/Cellar/vllm-metal/0.34.0` unmodified).
  - Verified patched imports: `mlx.core` -> `/Users/xapqrt/.gemini/antigravity/scratch/mlx-batch-invariant/python/mlx/core.cpython-312-darwin.so`, `vllm_metal` -> `/Users/xapqrt/.gemini/antigravity/scratch/vllm-metal-overlay/vllm_metal/__init__.py`.
  - Tight-KV STRESS flags: `--gpu-memory-utilization 0.35 --max-model-len 512 --block-size 16 --max-num-seqs 8 --max-num-batched-tokens 128 --enable-prefix-caching --num-gpu-blocks-override 34`, RSS watchdog `10240 MB`, `/health` watchdog `15s`.
- **30s Smoke Test (`--num-gpu-blocks-override 34`)**: `peak_kv_usage_perc=0.879` (`> 0.75`), `prefix_cache_hits=608.0` (`> 0`).
- **Phase A (Clean Exact-Zero Oracle Capture)**:
  - ORACLE mode (`--max-num-seqs 1 --disable-prefix-caching`): 3-prompt zero-drift calibration passed (`0.0` KL, `0.0` L_inf across all 3 prompts).
  - Captured clean `NATIVE_ECHO` baselines for `100` schedules (`886` ops) into `artifacts/exact_zero_hunt/kvfuzz_exact_zero.db` (tagged with `engine_env_fingerprint=36a75a4fcf21d0ee29fa20cf447e082e039aa3e7e323bd5301bff8a72966515a`).
- **Phase B (900s Exact-Zero Stress Campaign, `threshold_kl=1e-9`, `threshold_linf=1e-7`, `margin_flip_min=0.0`)**:
  - Fired all stateful mutators (`inject_prefix_collision` 15/16/17 & 31/32/33, `inject_eviction_storm`, `inject_midstream_cancel`, `inject_echo_abort`, `inject_salt_pair`, `inject_grammar_collision`, plus `PRESSURE_BURST`).
  - Executed `153` schedules / `1,851` ops in `903.49s` (`hunt_summary.json`):
    - `prefix_cache_hits=224.0` (`prefix_cache_queries=5961.0` at final scrape; interval hits up to `1488`), `peak_kv_usage_perc=1.0`, live `preemptions` up to `3`, `peak_rss_mb=2642.55 MB`.
    - `peak_coarse_kl=5.824e-06`, `peak_linf=0.125`, `findings_count=2` (`exact_zero_059` and `exact_zero_080`, both `coarse_kl_drift` on `DECODE_CHECK`).
- **Triage & 5-Pass `ddmin` (`exact_zero_080`, `victim=op_001`)**:
  - `finding_000` (`exact_zero_059`, `kl=5.824e-06, linf=0.1249`): `0/3` in isolated `STRESS_FULL_EPC`, `STRESS_SINGLE_OP_EPC`, and `STRESS_FULL_DPC` (`0.0` KL / L_inf).
  - `finding_001` (`exact_zero_080`, `kl=1.418e-06, linf=0.125`):
    - Control matrix: `STRESS_FULL_EPC` (`--enable-prefix-caching`, `conc=8`) **3/3 (`100%`)** vs `STRESS_SINGLE_OP_EPC` (`0/3`), `STRESS_FULL_DPC` (`0/3`), `STRESS_SINGLE_OP_DPC` (`0/3`) -> **classified as genuine `vllm-metal` stateful prefix-caching + concurrency race (`concurrent_race`)**.
    - 5-pass `ddmin`: minimized `12 -> 5` ops (`op_001`, `op_002`, `op_004`, `op_005`, `plain_009`), Pass 3 sequential (`conc=1`) `0/1` (`0.0` KL), Pass 5 3x cold gate `3/3 (100%)`.
    - Exported `artifacts/exact_zero_hunt/exact_zero_080/repro_exact_zero_080.py` and `ISSUE_REPORT.md`; standalone `repro_exact_zero_080.py` verified **3/3** stone-cold (`rc=1`, `STATUS: REPRODUCED`).
- **Cleanup**: Stopped all servers (`pgrep -fl "llama-server|vllm"` empty).
