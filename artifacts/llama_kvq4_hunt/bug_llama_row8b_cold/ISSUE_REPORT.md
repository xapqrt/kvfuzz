# Bug Report: `bug_llama_row8b_cold`

## Summary

- **Bug Class:** `linf_logprob_drift`
- **Timing Classification:** `concurrent_race`
- **Engine:** `llama_server` (`llama-server`)
- **Teacher Forcing Mode:** `checkpoint_prefix`
- **Victim Op:** `op_000`
- **Repro Rate:** `100%`
- **Cold-Start Repro Rate:** `3/3 (100%)`
- **Minimized Ops:** `22 -> 4`
- **First Divergent Position:** `None`
- **Max `coarse_kl_lower_bound`:** `0.015410`
- **Max `linf_shared` Error:** `0.420368`
- **Margin at Flip:** `None`

## Minimized Schedule

| op_id | kind | delay_ms | prompt_tokens | max_tokens | echo | cache_salt | canary_token |
|---|---|---:|---:|---:|---|---|---|
| `op_000` | `teacher_forced_check` | 0 | 1 | 1 | True | `None` | `None` |
| `op_004` | `teacher_forced_check` | 0 | 1 | 1 | True | `None` | `None` |
| `op_005` | `decode_check` | 0 | 1 | 4 | False | `None` | `None` |
| `op_006` | `teacher_forced_check` | 0 | 1 | 1 | True | `None` | `None` |

## Reproduction

```bash
python repro_bug_llama_row8b_cold.py --base-url http://127.0.0.1:18101
```

Exit code `1` indicates the bug reproduced; exit code `0` indicates it is fixed.

## Row 8b Minimal-Flag Isolation (`mut_191`, 22 ops)

Oracle baseline: `--parallel 1 --no-cache-prompt --no-cont-batching --cache-ram 0 --flash-attn off --cache-type-k q4_0 --cache-type-v f16 -c 2048 --metrics`.

| Config | Stress Flags (beyond `-c 2048 --metrics`) | Repro | Max KL | Max L_inf |
|---|---|---:|---:|---:|
| `8b-Minimal` | `--flash-attn off --cache-type-k q4_0 --cache-type-v f16 --no-cache-prompt --cache-reuse 0 --cont-batching --parallel 4` | `3/3` | `0.589334` | `2.441742` |
| `8b-SingleSlot Control` | `--flash-attn off --cache-type-k q4_0 --cache-type-v f16 --no-cache-prompt --cache-reuse 0 --no-cont-batching --parallel 1` | `0/3` | `0.000000` | `0.000000` |

## 3x Cold-Start Verification & Greedy Output Check

- **3x Cold-Start Repro (`repro_bug_llama_row8b_cold.py` against `8b-Minimal`):** `3/3` exited `1` (`STATUS: REPRODUCED`), with `op_000` pos 0 `kl=0.015410, linf=0.420368` and `op_005` (`decode_check`, `echo=False`, `max_tokens=4`) pos 1 argmax flip `0` -> `1` (`kl=0.141909, linf=0.992231`) and pos 0 flip `0` -> `_` (`kl=0.003110, linf=0.255315`).
- **Greedy Output Check (`max_tokens=32, temperature=0.0, seed=42, echo=False`):**
  - Minimized 4-op `op_000` (`s0000_968`): Oracle `"00000000000000000000000000000000"` vs Stress `"00000000000000000000000000000000"` (no flip).
  - Minimized 4-op `op_005` (`seedpfx000_968`): Oracle `"00000000000000000000000000000000"` vs Stress `"00000000000000000000000000000000"` (no flip).
  - Full 22-op `op_000`: Oracle `" s0015_111 s0016_111 s0016_111 s0017"` vs Stress `" s0015_111 s0016_111 s0016_111 s0017"` (no flip).
