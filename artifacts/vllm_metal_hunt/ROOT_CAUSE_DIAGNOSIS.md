# Root-Cause Diagnosis: `bug_hunt_078_prefix_16_cold` (`vllm-metal 0.34.0`)

## Conclusion

**Not a bug in `vllm_metal`'s chunked-prefill / paged-attention / `prompt_logprobs` implementation.**
The divergence in `repro_bug_hunt_078_prefix_16_cold.py` (`kl=0.746633`, `linf=1.777555`, `argmax` flip at `pos=104`) and `escalation_report.json` (Test 1A & Test 1B) is caused by **MLX `quantized_matmul` / `bfloat16` GEMM kernel-dispatch non-associativity across sequence length `M`**, which occurs identically in **unpatched `mlx_lm`** without `vllm_metal`.

Because this originates in MLX's `M`-dependent Metal GEMM kernel selection (`M <= 64`, `65 <= M <= 128`, `M >= 129`) and `bfloat16` (7-bit mantissa) rounding compounding across 28 layers of `mlx-community/Qwen3-0.6B-4bit`, there is no valid surgical patch in `vllm_metal` that can make `M=128` + `M=41` bitwise-identical to `M=169` without changing the model dtype or disabling/padding chunked prefill.

---

## Environment

- **Hardware:** Apple M4 (`sysctl -n machdep.cpu.brand_string` -> `Apple M4`)
- **vLLM / vllm-metal:** `0.34.0` (`/opt/homebrew/Cellar/vllm-metal/0.34.0/libexec/lib/python3.12/site-packages/vllm_metal`)
- **Model:** `mlx-community/Qwen3-0.6B-4bit` (`bfloat16` activations, 4-bit quantized weights, 28 layers)

---

## Chunked-Prefill Path Audit in `vllm_metal`

All `vllm_metal` chunked-prefill components were traced and verified exact:

1. **Chunk slicing & metadata (`vllm_metal/v1/model_runner.py`):**
   - `_collect_prefill_chunk` (L2908–2937): slices `state.token_ids[computed_tokens:target_len]`, sets `start_pos=computed_tokens`, `prompt_len=state.prompt_len if not is_intermediate else None`.
   - `_build_prefill_pack` (L2970–3010): attaches `full_prompt_token_ids=list(state.token_ids)` whenever `start_pos > 0` or `self._prompt_logprobs_tracker.wants(prefill.req_id)`.
   - `_start_paged_forward` (L1462–1794): sets `all_rows_consumed=(needs_prompt_logprob_rows or ...)` (L1582–1584) and skips `intermediate_forward` / `_paged_logits_layout` row pruning when `needs_prompt_logprob_rows` is True (L1728, L1736).
   - `_gather_prefill_prompt_logprobs` (L2232–2281): passes `logits[0, seg_start:seg_end, :]` to `PromptLogprobsTracker.observe_chunk`.
2. **Prompt logprobs accumulation (`vllm_metal/v1/prompt_logprobs.py`):**
   - `prompt_logprobs_window` (L41–51) and `PromptLogprobsTracker.observe_chunk` (L98–142): verified bitwise identical between `[0:128] + [128:169]` and `[0:169]`.
3. **Paged attention context & RoPE (`vllm_metal/attention/context.py`, `vllm_metal/attention/impls/varlen_rope_compat.py`):**
   - `prepare_grouped` (L319–334): maps `range(start_pos, start_pos + num_tokens)` to `slot_mapping`, sets `context_lens = [start_pos + num_tokens]`, `offsets = [start_pos]`.
   - `apply_packed_rope` (L210–229): applies `rope_fn(..., offset=off)` with `off = start_pos`.
4. **Tiled Metal kernel & KV write (`vllm_metal/attention/impls/sdpa.py`, `vllm_metal/metal/kernels_v2/pagedattention_tiled.metal`):**
   - Verified directly via `ops.reshape_and_cache` + `ops.paged_attention_primitive`: `chunk1 (128)` vs `full[:128]` has `0.0` max diff, and `chunk2 (41, start_pos=128)` vs `full[128:]` has `0.0` max diff.

---

## Root Cause of Test 1A & Test 1B Divergence

Direct measurements on `mlx-community/Qwen3-0.6B-4bit`:

1. **MLX `quantized_matmul` (`q_proj`, `mlp`) depends on `M`:**
   - `q_proj` vs `M=2150`:
     - `M = 1..64`: `1.52588e-05`
     - `M = 65..128`: `3.72529e-09`
     - `M >= 129` (`129, 169, 256, 512, 1024, 2048`): **`0.0` (bitwise identical)**
   - `mlp` vs `M=169`: `M=128` differs by `5.96e-08`; `M=129` differs by `6.10e-05`.
2. **Compounding across 28 layers in unpatched `mlx_lm` (no `vllm_metal`):**
   - `tokens[:128]` vs `tokens[:169][:128]` in unpatched `mlx_lm`:
     - Layer 0: `0.015625`
     - Layer 1: `0.031250`
     - Layer 13: `2.000000`
     - Layer 27: `10.000000`
     - Logprobs max diff: `0.781231` (at pos 91).
   - `tokens[:2048]` vs `tokens[:2150][:2048]` in unpatched `mlx_lm`:
     - Max logit diff across all 2048 positions: **`0.0` (bitwise identical)**.
3. **Why Test 1A (`chunk=128, L=169`) and Test 1B (`chunk=2048, L=2150`) behave as observed:**
   - **Test 1A (`chunk=128, L=169`):** Chunk 1 (`M=128`) vs Control (`M=169`) crosses the `M <= 128` vs `M >= 129` `quantized_matmul` kernel boundary, so **positions `1..128` already diverge** (compounding to `kl=0.746633, linf=1.777555` at `pos=104`), and Chunk 2 (`M=41`) hits the `M <= 64` kernel, diverging on `129..169` and decode (`M=1`).
   - **Test 1B (`chunk=2048, L=2150`):** Chunk 1 (`M=2048`) and Control (`M=2150`) both use the large-`M` kernel, yielding **`0.0` divergence across `0..2048`**. Chunk 2 (`M = 102 <= 128`) switches to the `65..128` kernel, causing divergence in `2049..2150` (`linf=0.5`) and perturbing the KV cache entries for `2049..2150`, which propagates to decode (`linf=0.435`).
