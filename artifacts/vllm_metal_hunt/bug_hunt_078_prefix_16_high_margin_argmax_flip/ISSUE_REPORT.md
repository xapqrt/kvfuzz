# Bug Report: `bug_hunt_078_prefix_16_high_margin_argmax_flip`

## Summary

- **Bug Class:** `high_margin_argmax_flip`
- **Timing Classification:** `sequential_state_bug`
- **Engine:** `vllm_metal` (`0.34.0`)
- **Teacher Forcing Mode:** `native_echo`
- **Victim Op:** `op_002`
- **Repro Rate:** `100%`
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
python repro_bug_hunt_078_prefix_16_high_margin_argmax_flip.py --base-url http://127.0.0.1:18101
```

Exit code `1` indicates the bug reproduced; exit code `0` indicates it is fixed.
