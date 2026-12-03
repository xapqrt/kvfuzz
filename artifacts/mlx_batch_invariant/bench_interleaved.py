#!/usr/bin/env python3
"""P2A: Thermally Controlled Interleaved A/B/C Benchmarks (AOT_0 vs JIT_0 vs JIT_1)."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

MODEL_ID = "mlx-community/Qwen3-0.6B-4bit"
VLLM_PY = "/opt/homebrew/Cellar/vllm-metal/0.34.0/libexec/bin/python3.12"
LOCAL_PYTHONPATH = "/Users/xapqrt/.gemini/antigravity/scratch/mlx-batch-invariant/python"

WARMUP = 1
ITERS = 3
INITIAL_COOLDOWN_S = 20
RETRY_COOLDOWN_S = 40
MAX_RETRIES = 2

CONFIGS = {
    "AOT_0": {"py_path": None, "inv_val": "0"},
    "JIT_0": {"py_path": LOCAL_PYTHONPATH, "inv_val": "0"},
    "JIT_1": {"py_path": LOCAL_PYTHONPATH, "inv_val": "1"},
}

ROTATIONS = [
    ["AOT_0", "JIT_0", "JIT_1"],  # A,B,C
    ["JIT_0", "JIT_1", "AOT_0"],  # B,C,A
    ["JIT_1", "AOT_0", "JIT_0"],  # C,A,B
    ["AOT_0", "JIT_1", "JIT_0"],  # A,C,B
    ["JIT_0", "AOT_0", "JIT_1"],  # B,A,C
]

DECODE_SPECS = {
    "decode_M1": {"batch_size": 1, "gen_tokens": 128},
    "decode_B4": {"batch_size": 4, "gen_tokens": 128},
    "decode_B8": {"batch_size": 8, "gen_tokens": 128},
    "decode_B16": {"batch_size": 16, "gen_tokens": 64},
    "decode_B32": {"batch_size": 32, "gen_tokens": 64},
}

PREFILL_LENS = [16, 64, 128, 169, 512, 2048]
PREFILL_SPECS = {f"prefill_{L}": {"length": L} for L in PREFILL_LENS}
ALL_WORKLOADS = list(DECODE_SPECS.keys()) + list(PREFILL_SPECS.keys())


def read_pmset_therm() -> str:
    res = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True)
    return (res.stdout or res.stderr or "").strip()


def run_worker(config_name: str, workload_keys: list[str], out_path: str) -> None:
    import mlx.core as mx
    import mlx_lm
    from mlx_lm.sample_utils import make_sampler

    model, tokenizer = mlx_lm.load(MODEL_ID)
    sampler = make_sampler(temp=0.0)

    base_text = (
        "Explain the mathematics of Fourier transforms, Laplace transforms, "
        "and discrete-time signal processing in thorough detail, including "
        "convergence, convolution theorems, Parseval's identity, windowing, "
        "and fast algorithms. "
    ) * 140
    base_tokens = tokenizer.encode(base_text, add_special_tokens=False)
    if len(base_tokens) < 2048:
        base_tokens = base_tokens * ((2048 // len(base_tokens)) + 2)

    results: dict[str, dict] = {}

    for wk in workload_keys:
        if wk in DECODE_SPECS:
            spec = DECODE_SPECS[wk]
            bs = spec["batch_size"]
            gen_toks = spec["gen_tokens"]
            if bs == 1:
                prompt = base_tokens[:32]
                for _ in range(WARMUP):
                    for _ in mlx_lm.stream_generate(
                        model, tokenizer, prompt, max_tokens=gen_toks, sampler=sampler
                    ):
                        pass
                    mx.synchronize()
                tps_vals = []
                for _ in range(ITERS):
                    mx.synchronize()
                    last_resp = None
                    for r in mlx_lm.stream_generate(
                        model, tokenizer, prompt, max_tokens=gen_toks, sampler=sampler
                    ):
                        last_resp = r
                    mx.synchronize()
                    assert last_resp is not None
                    tps_vals.append(float(last_resp.generation_tps))
                results[wk] = {
                    "metric": "tps",
                    "value": statistics.median(tps_vals),
                    "iters": tps_vals,
                }
            else:
                prompts = [base_tokens[i * 8 : i * 8 + 32] for i in range(bs)]
                for _ in range(WARMUP):
                    mlx_lm.batch_generate(
                        model, tokenizer, prompts, max_tokens=gen_toks, sampler=sampler, verbose=False
                    )
                    mx.synchronize()
                tps_vals = []
                for _ in range(ITERS):
                    mx.synchronize()
                    bres = mlx_lm.batch_generate(
                        model, tokenizer, prompts, max_tokens=gen_toks, sampler=sampler, verbose=False
                    )
                    mx.synchronize()
                    st = bres.stats
                    tps_vals.append(float(st.generation_tokens) / float(st.decode_time))
                results[wk] = {
                    "metric": "tps",
                    "value": statistics.median(tps_vals),
                    "iters": tps_vals,
                }
        elif wk in PREFILL_SPECS:
            L = PREFILL_SPECS[wk]["length"]
            prompt = base_tokens[:L]
            for _ in range(WARMUP):
                for _ in mlx_lm.stream_generate(
                    model, tokenizer, prompt, max_tokens=1, sampler=sampler
                ):
                    pass
                mx.synchronize()
            ttft_vals = []
            for _ in range(ITERS):
                mx.synchronize()
                t0 = time.perf_counter()
                last_resp = None
                for r in mlx_lm.stream_generate(
                    model, tokenizer, prompt, max_tokens=1, sampler=sampler
                ):
                    last_resp = r
                mx.synchronize()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                assert last_resp is not None
                ttft_vals.append(dt_ms)
            results[wk] = {
                "metric": "ttft_ms",
                "value": statistics.median(ttft_vals),
                "iters": ttft_vals,
            }

    payload = {
        "config": config_name,
        "mlx_core_file": mx.__file__,
        "mlx_batch_invariant": os.environ.get("MLX_BATCH_INVARIANT", "unset"),
        "results": results,
    }
    Path(out_path).write_text(json.dumps(payload, indent=2))


def compute_stats(vals: list[float]) -> dict:
    assert len(vals) == 5, f"Expected 5 rounds, got {len(vals)}"
    s = sorted(vals)
    med = statistics.median(s)
    p25 = s[1]
    p75 = s[3]
    iqr = p75 - p25
    iqr_over_med = iqr / med if med != 0 else 0.0
    drift_pct = (vals[4] - vals[0]) / med * 100.0 if med != 0 else 0.0
    abs_drift_ratio = abs(vals[4] - vals[0]) / med if med != 0 else 0.0
    return {
        "rounds": vals,
        "median": med,
        "p25": p25,
        "p75": p75,
        "iqr": iqr,
        "iqr_over_median": iqr_over_med,
        "round_drift_pct": drift_pct,
        "abs_drift_ratio": abs_drift_ratio,
        "drifted": (iqr_over_med > 0.08) or (abs_drift_ratio > 0.10),
    }


def run_rounds(
    workloads: list[str],
    cooldown_s: int,
    tmp_dir: Path,
    tag: str,
) -> tuple[dict[str, dict[str, list[float]]], list[dict]]:
    per_wk_cfg: dict[str, dict[str, list[float]]] = {
        wk: {cfg: [] for cfg in CONFIGS} for wk in workloads
    }
    therm_logs: list[dict] = []
    wk_arg = ",".join(workloads)
    first_run = True

    for r_idx, order in enumerate(ROTATIONS, start=1):
        for cfg in order:
            if not first_run:
                print(f"[{tag}] Cooldown {cooldown_s}s before round {r_idx} {cfg}...", flush=True)
                time.sleep(cooldown_s)
            first_run = False

            therm = read_pmset_therm()
            therm_logs.append(
                {
                    "tag": tag,
                    "round": r_idx,
                    "config": cfg,
                    "cooldown_s": cooldown_s,
                    "therm": therm,
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                }
            )
            print(f"[{tag}] Round {r_idx}/5 {cfg} (workloads={len(workloads)}) | therm: {therm.splitlines()[0] if therm else 'n/a'}", flush=True)

            cfg_spec = CONFIGS[cfg]
            env = os.environ.copy()
            env["MLX_BATCH_INVARIANT"] = cfg_spec["inv_val"]
            if cfg_spec["py_path"]:
                env["PYTHONPATH"] = cfg_spec["py_path"]
            else:
                env.pop("PYTHONPATH", None)

            out_f = tmp_dir / f"{tag}_r{r_idx}_{cfg}.json"
            subprocess.run(
                [
                    VLLM_PY,
                    __file__,
                    "--worker",
                    "--config",
                    cfg,
                    "--workloads",
                    wk_arg,
                    "--out",
                    str(out_f),
                ],
                env=env,
                check=True,
            )
            data = json.loads(out_f.read_text())
            for wk in workloads:
                per_wk_cfg[wk][cfg].append(float(data["results"][wk]["value"]))

    return per_wk_cfg, therm_logs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--config", default="")
    parser.add_argument("--workloads", default="")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    if args.worker:
        wks = [x.strip() for x in args.workloads.split(",") if x.strip()]
        run_worker(args.config, wks, args.out)
        return

    art_dir = Path(__file__).resolve().parent
    all_therm_logs: list[dict] = []
    retry_history: list[dict] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        raw_rounds, logs = run_rounds(ALL_WORKLOADS, INITIAL_COOLDOWN_S, tmp, "init")
        all_therm_logs.extend(logs)

        stats_by_wk: dict[str, dict[str, dict]] = {}
        for wk in ALL_WORKLOADS:
            stats_by_wk[wk] = {cfg: compute_stats(raw_rounds[wk][cfg]) for cfg in CONFIGS}

        for retry_idx in range(1, MAX_RETRIES + 1):
            drifted_wks = [
                wk
                for wk in ALL_WORKLOADS
                if any(stats_by_wk[wk][cfg]["drifted"] for cfg in CONFIGS)
            ]
            if not drifted_wks:
                break
            print(
                f"[thermal-gate] Retry {retry_idx}/{MAX_RETRIES}: drifted workloads={drifted_wks}, bumping cooldown to {RETRY_COOLDOWN_S}s",
                flush=True,
            )
            retry_history.append(
                {
                    "retry": retry_idx,
                    "cooldown_s": RETRY_COOLDOWN_S,
                    "drifted_workloads": drifted_wks,
                }
            )
            for wk in drifted_wks:
                print(f"[thermal-gate] Cooldown {RETRY_COOLDOWN_S}s before re-running {wk}...", flush=True)
                time.sleep(RETRY_COOLDOWN_S)
                wk_rounds, wk_logs = run_rounds([wk], RETRY_COOLDOWN_S, tmp, f"retry{retry_idx}_{wk}")
                all_therm_logs.extend(wk_logs)
                stats_by_wk[wk] = {cfg: compute_stats(wk_rounds[wk][cfg]) for cfg in CONFIGS}

    summary = {"decode": {}, "prefill": {}}
    worst_iqr_med = {"value": 0.0, "workload": None, "config": None}
    worst_abs_drift = {"value": 0.0, "workload": None, "config": None}

    for wk in ALL_WORKLOADS:
        for cfg in CONFIGS:
            st = stats_by_wk[wk][cfg]
            if st["iqr_over_median"] > worst_iqr_med["value"]:
                worst_iqr_med = {"value": st["iqr_over_median"], "workload": wk, "config": cfg}
            if st["abs_drift_ratio"] > worst_abs_drift["value"]:
                worst_abs_drift = {"value": st["abs_drift_ratio"], "workload": wk, "config": cfg}

        a0 = stats_by_wk[wk]["AOT_0"]["median"]
        j0 = stats_by_wk[wk]["JIT_0"]["median"]
        j1 = stats_by_wk[wk]["JIT_1"]["median"]
        if wk in DECODE_SPECS:
            row = {
                "configs": stats_by_wk[wk],
                "jit0_vs_aot0_pct": (j0 - a0) / a0 * 100.0,
                "jit1_vs_jit0_pct": (j1 - j0) / j0 * 100.0,
                "jit1_vs_aot0_pct": (j1 - a0) / a0 * 100.0,
            }
            summary["decode"][wk] = row
        else:
            row = {
                "configs": stats_by_wk[wk],
                "jit0_vs_aot0_pct": (j0 - a0) / a0 * 100.0,
                "jit1_vs_jit0_pct": (j1 - j0) / j0 * 100.0,
                "jit1_vs_aot0_pct": (j1 - a0) / a0 * 100.0,
            }
            summary["prefill"][wk] = row

    b16_vs_jit0 = summary["decode"]["decode_B16"]["jit1_vs_jit0_pct"]
    b16_vs_aot0 = summary["decode"]["decode_B16"]["jit1_vs_aot0_pct"]
    b32_vs_jit0 = summary["decode"]["decode_B32"]["jit1_vs_jit0_pct"]
    b32_vs_aot0 = summary["decode"]["decode_B32"]["jit1_vs_aot0_pct"]

    out_payload = {
        "model": MODEL_ID,
        "warmup": WARMUP,
        "iters_per_round": ITERS,
        "rounds": 5,
        "rotations": ROTATIONS,
        "initial_cooldown_s": INITIAL_COOLDOWN_S,
        "retry_cooldown_s": RETRY_COOLDOWN_S,
        "retry_history": retry_history,
        "worst_iqr_over_median": worst_iqr_med,
        "worst_abs_drift_ratio": worst_abs_drift,
        "b_ge_16_verdict": {
            "B16_jit1_vs_jit0_pct": b16_vs_jit0,
            "B16_jit1_vs_aot0_pct": b16_vs_aot0,
            "B32_jit1_vs_jit0_pct": b32_vs_jit0,
            "B32_jit1_vs_aot0_pct": b32_vs_aot0,
            "speedup_survives_vs_jit0": (b16_vs_jit0 > 0) and (b32_vs_jit0 > 0),
            "speedup_survives_vs_aot0": (b16_vs_aot0 > 0) and (b32_vs_aot0 > 0),
        },
        "summary": summary,
        "thermal_logs": all_therm_logs,
    }

    out_json = art_dir / "bench_interleaved.json"
    out_json.write_text(json.dumps(out_payload, indent=2))
    print(f"\nWrote {out_json}", flush=True)
    print(f"Worst IQR/median: {worst_iqr_med}", flush=True)
    print(f"Worst abs(r5-r1)/median: {worst_abs_drift}", flush=True)


if __name__ == "__main__":
    main()
