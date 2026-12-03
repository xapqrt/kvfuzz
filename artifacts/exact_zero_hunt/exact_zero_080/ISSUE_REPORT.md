# Bug Report: `exact_zero_080`

## Summary

- **Bug Class:** `coarse_kl_drift`
- **Timing Classification:** `concurrent_race`
- **Engine:** `vllm_metal` (`vllm-metal`)
- **Teacher Forcing Mode:** `native_echo`
- **Victim Op:** `op_001`
- **Repro Rate:** `100%`
- **Cold-Start Repro Rate:** `3/3 (100%)`
- **Minimized Ops:** `12 -> 5`
- **First Divergent Position:** `None`
- **Max `coarse_kl_lower_bound`:** `0.000001`
- **Max `linf_shared` Error:** `0.125000`
- **Margin at Flip:** `None`

## Minimized Schedule

| op_id | kind | delay_ms | prompt_tokens | max_tokens | echo | cache_salt | canary_token |
|---|---|---:|---:|---:|---|---|---|
| `op_001` | `decode_check` | 25 | 16 | 4 | False | `None` | `None` |
| `op_002` | `teacher_forced_check` | 10 | 17 | 1 | True | `None` | `None` |
| `op_004` | `teacher_forced_check` | 5 | 32 | 1 | True | `None` | `None` |
| `op_005` | `decode_check` | 25 | 33 | 4 | False | `None` | `None` |
| `plain_009` | `decode_check` | 5 | 18 | 4 | False | `None` | `None` |

## Reproduction

```bash
python repro_exact_zero_080.py --base-url http://127.0.0.1:18101
```

Exit code `1` indicates the bug reproduced; exit code `0` indicates it is fixed.
