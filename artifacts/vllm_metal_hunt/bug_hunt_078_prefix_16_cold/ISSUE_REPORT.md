# Bug Report: `bug_hunt_078_prefix_16_cold`

## Summary

- **Bug Class:** `high_margin_argmax_flip`
- **Timing Classification:** `sequential_state_bug`
- **Engine:** `vllm_metal` (`0.34.0`)
- **Teacher Forcing Mode:** `native_echo`
- **Victim Op:** `op_002`
- **Repro Rate:** `100%`
- **Cold-Start Repro Rate:** `3/3 (100%)`
- **Minimized Ops:** `10 -> 1`
- **First Divergent Position:** `None`
- **Max `coarse_kl_lower_bound`:** `0.746633`
- **Max `linf_shared` Error:** `1.777555`
- **Margin at Flip:** `0.7538745067319924`

## Minimized Schedule

| op_id | kind | delay_ms | prompt_tokens | max_tokens | echo | cache_salt | canary_token |
|---|---|---:|---:|---:|---|---|---|
| `op_002` | `teacher_forced_check` | 0 | 17 | 1 | True | `None` | `None` |

## Reproduction

```bash
PYTHONPATH="" uv run python repro_bug_hunt_078_prefix_16_cold.py --base-url http://127.0.0.1:18001
```

Exit code `1` indicates the bug reproduced; exit code `0` indicates it is fixed.

## Control Verification

| Control | Server Flags (on `mlx-community/Qwen3-0.6B-4bit`) | Outcome | Exit Code | Max `coarse_kl_lower_bound` | Max `linf_shared` |
|---|---|---|---:|---:|---:|
| Control 1 (`--disable-prefix-caching`) | `--gpu-memory-utilization 0.35 --max-model-len 512 --block-size 16 --max-num-seqs 8 --max-num-batched-tokens 128 --disable-prefix-caching` | `REPRODUCED` | `1` | `0.746633` | `1.777555` |
| Control 2 (no `--max-num-batched-tokens 128`) | `--gpu-memory-utilization 0.35 --max-model-len 512 --block-size 16 --max-num-seqs 8 --enable-prefix-caching` | `FIXED` | `0` | `0.000000` | `0.000000` |

This isolates `--max-num-batched-tokens 128` (chunked prefill) as the triggering condition; prefix caching is not required.

## Independent 3x Cold-Start Verification

Executed against 3 fresh stone-cold `vllm serve` instances (standard Stress flags, without `VLLM_SERVER_DEV_MODE=1`) via `PYTHONPATH="" uv run python artifacts/vllm_metal_hunt/bug_hunt_078_prefix_16_cold/repro_bug_hunt_078_prefix_16_cold.py --base-url http://127.0.0.1:18001`:

- **Trial 1:** `EXIT_CODE=1` (`REPRODUCED`), `first_divergent_pos=None` (peak at `pos=104`), `max_coarse_kl_lower_bound=0.746633`, `max_linf_error=1.777555`, `margin_at_flip=0.7538745067319924`
- **Trial 2:** `EXIT_CODE=1` (`REPRODUCED`), `first_divergent_pos=None` (peak at `pos=104`), `max_coarse_kl_lower_bound=0.746633`, `max_linf_error=1.777555`, `margin_at_flip=0.7538745067319924`
- **Trial 3:** `EXIT_CODE=1` (`REPRODUCED`), `first_divergent_pos=None` (peak at `pos=104`), `max_coarse_kl_lower_bound=0.746633`, `max_linf_error=1.777555`, `margin_at_flip=0.7538745067319924`
