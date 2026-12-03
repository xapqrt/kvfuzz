# Bug Report: `bug_kvq4_fa_cold`

## Summary

- **Bug Class:** `linf_logprob_drift`
- **Timing Classification:** `concurrent_race`
- **Engine:** `llama_server` (`llama-server`)
- **Teacher Forcing Mode:** `checkpoint_prefix`
- **Victim Op:** `op_001`
- **Repro Rate:** `67%`
- **Cold-Start Repro Rate:** `2/3 (67%)`
- **Minimized Ops:** `22 -> 2`
- **First Divergent Position:** `None`
- **Max `coarse_kl_lower_bound`:** `0.002766`
- **Max `linf_shared` Error:** `1.638822`
- **Margin at Flip:** `None`

## Minimized Schedule

| op_id | kind | delay_ms | prompt_tokens | max_tokens | echo | cache_salt | canary_token |
|---|---|---:|---:|---:|---|---|---|
| `op_001` | `decode_check` | 0 | 16 | 4 | False | `None` | `None` |
| `op_004` | `teacher_forced_check` | 0 | 15 | 1 | True | `None` | `None` |

## Reproduction

```bash
python repro_bug_kvq4_fa_cold.py --base-url http://127.0.0.1:18101
```

Exit code `1` indicates the bug reproduced; exit code `0` indicates it is fixed.

## Flag-Isolation Ablation Matrix (`mut_191`, 22 ops)

Each row captures a fresh clean Oracle baseline (`--parallel 1 --no-cache-prompt --no-cont-batching --cache-ram 0 -c 2048`) with that row's `--flash-attn` and `--cache-type-k/v` flags, stops Oracle, then replays `mut_191` 3 times on a freshly restarted Stress server (`-c 2048 --metrics`).

| Row | Stress Flags (beyond `-c 2048 --metrics`) | Status | Repro | Max KL | Max L_inf |
|---|---|---|---:|---:|---:|
| Row 1 | `--flash-attn on --cache-type-k q4_0 --cache-type-v q4_0 --context-shift --cache-prompt --cache-reuse 16 --cont-batching --parallel 4` | ok | `3/3` | `0.720879` | `2.937846` |
| Row 2 | `--flash-attn on --cache-type-k q4_0 --cache-type-v q4_0 --context-shift --cache-prompt --cache-reuse 0 --cont-batching --parallel 4` | ok | `3/3` | `0.720879` | `2.937846` |
| Row 3 | `--flash-attn on --cache-type-k q4_0 --cache-type-v q4_0 --context-shift --no-cache-prompt --cache-reuse 0 --cont-batching --parallel 4` | ok | `3/3` | `0.720879` | `2.937846` |
| Row 4 | `--flash-attn on --cache-type-k q4_0 --cache-type-v q4_0 --cache-prompt --cache-reuse 16 --cont-batching --parallel 4` | ok | `3/3` | `0.289002` | `2.311912` |
| Row 5 | `--flash-attn on --cache-type-k q4_0 --cache-type-v q4_0 --cache-prompt --cache-reuse 16 --parallel 1 --no-cont-batching` | ok | `3/3` | `0.419787` | `2.413294` |
| Row 6 | `--flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 --context-shift --cache-prompt --cache-reuse 16 --cont-batching --parallel 4` | ok | `1/3` | `0.004503` | `0.400590` |
| Row 7 | `--flash-attn on --cache-type-k f16 --cache-type-v f16 --context-shift --cache-prompt --cache-reuse 16 --cont-batching --parallel 4` | ok | `0/3` | `0.000006` | `0.013133` |
| Row 8a | `--flash-attn off --cache-type-k q8_0 --cache-type-v q8_0 --context-shift --cache-prompt --cache-reuse 16 --cont-batching --parallel 4` | Rejected (`Engine llama_server exited prematurely with code 1: llama_init_from_model: quantized V cache requires flash_attn to be enabled`) | N/A | N/A | N/A |
| Row 8b | `--flash-attn off --cache-type-k q4_0 --cache-type-v f16 --context-shift --cache-prompt --cache-reuse 16 --cont-batching --parallel 4` | ok | `3/3` | `1.883576` | `3.479375` |

**Minimal Triggering Flags Selected:** `--flash-attn on --cache-type-k q4_0 --cache-type-v q4_0 --cache-prompt --cache-reuse 16 --parallel 1 --no-cont-batching` (Row 5: single-slot, no continuous batching, no context-shift; reproduces `3/3` cold with `max_coarse_kl=0.419787`, `max_linf=2.413294`).
