# Bug Report: `bug_kvq4_linf`

## Summary

- **Bug Class:** `linf_logprob_drift`
- **Timing Classification:** `concurrent_race`
- **Engine:** `llama_server` (`llama-server`)
- **Teacher Forcing Mode:** `checkpoint_prefix`
- **Victim Op:** `op_001`
- **Repro Rate:** `100%`
- **Minimized Ops:** `22 -> 2`
- **First Divergent Position:** `None`
- **Max `coarse_kl_lower_bound`:** `0.002496`
- **Max `linf_shared` Error:** `1.086627`
- **Margin at Flip:** `None`

## Minimized Schedule

| op_id | kind | delay_ms | prompt_tokens | max_tokens | echo | cache_salt | canary_token |
|---|---|---:|---:|---:|---|---|---|
| `op_001` | `decode_check` | 0 | 16 | 4 | False | `None` | `None` |
| `op_003` | `decode_check` | 0 | 31 | 4 | False | `None` | `None` |

## Reproduction

```bash
python repro_bug_kvq4_linf.py --base-url http://127.0.0.1:18101
```

Exit code `1` indicates the bug reproduced; exit code `0` indicates it is fixed.
