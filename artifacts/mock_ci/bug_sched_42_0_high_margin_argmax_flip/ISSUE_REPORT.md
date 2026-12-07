# Bug Report: `bug_sched_42_0_high_margin_argmax_flip`

## Summary

- **Bug Class:** `high_margin_argmax_flip`
- **Timing Classification:** `concurrent_race`
- **Engine:** `mock_buggy` (`0.1.0-mock`)
- **Teacher Forcing Mode:** `native_echo`
- **Victim Op:** `op_000`
- **Repro Rate:** `100%`
- **Cold-Start Repro Rate:** `3/3 (100%)`
- **Minimized Ops:** `10 -> 2`
- **First Divergent Position:** `13`
- **Max `coarse_kl_lower_bound`:** `4.092245`
- **Max `linf_shared` Error:** `4.750000`
- **Margin at Flip:** `0.9117606242709436`

## Minimized Schedule

| op_id | kind | delay_ms | prompt_tokens | max_tokens | echo | cache_salt | canary_token |
|---|---|---:|---:|---:|---|---|---|
| `op_000` | `teacher_forced_check` | 0 | 13 | 1 | True | `None` | `None` |
| `op_001` | `decode_check` | 0 | 1 | 4 | False | `None` | `None` |

## Reproduction

```bash
python repro_bug_sched_42_0_high_margin_argmax_flip.py --base-url http://127.0.0.1:18101
```

Exit code `1` indicates the bug reproduced; exit code `0` indicates it is fixed.
