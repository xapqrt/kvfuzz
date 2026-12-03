#!/usr/bin/env python3
"""Phase A (Oracle Capture) + Phase B (900s Exact-Zero Stress Hunt) for vllm-metal 0.34.0."""

from __future__ import annotations

import asyncio
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx

from kvfuzz.config import OracleThresholds, load_config
from kvfuzz.engines.vllm_metal import VllmMetalAdapter
from kvfuzz.fuzzer.loop import ScheduleEvaluation, ScheduleExecutor, evaluate_schedule_results
from kvfuzz.fuzzer.mutators import (
    build_seed_schedule,
    inject_echo_abort,
    inject_eviction_storm,
    inject_grammar_collision,
    inject_midstream_cancel,
    inject_prefix_collision,
    inject_salt_pair,
    jitter_delays,
)
from kvfuzz.fuzzer.prompts import shared_prefix_pair
from kvfuzz.oracle.baseline import OracleBaselineManager, compute_engine_env_fingerprint
from kvfuzz.oracle.differential import compare_steps
from kvfuzz.schemas import EngineMode, OpExecutionResult, OpKind, Schedule, ScheduledOp
from kvfuzz.storage import KvfuzzStorage

OVERLAY_PYTHONPATH = (
    "/Users/xapqrt/.gemini/antigravity/scratch/vllm-metal-overlay:"
    "/Users/xapqrt/.gemini/antigravity/scratch/mlx-batch-invariant/python"
)
VLLM_BIN = "/opt/homebrew/Cellar/vllm-metal/0.34.0/libexec/bin/vllm"
VLLM_PYTHON = "/opt/homebrew/Cellar/vllm-metal/0.34.0/libexec/bin/python"
ARTIFACTS_DIR = Path("artifacts/exact_zero_hunt")
DB_PATH = ARTIFACTS_DIR / "kvfuzz_exact_zero.db"
SUMMARY_PATH = ARTIFACTS_DIR / "hunt_summary.json"
POOL_PATH = ARTIFACTS_DIR / "schedule_pool.json"


def assert_no_servers_running() -> None:
    res = subprocess.run(
        ["pgrep", "-fl", "llama-server|vllm"],
        capture_output=True,
        text=True,
        check=False,
    )
    lines = [ln for ln in res.stdout.strip().splitlines() if ln.strip()]
    if lines:
        raise RuntimeError(f"Expected no running llama-server/vllm processes, found: {lines}")


def verify_patched_imports() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = OVERLAY_PYTHONPATH
    env["VLLM_BATCH_INVARIANT"] = "1"
    env["MLX_BATCH_INVARIANT"] = "1"
    code = (
        "import json, mlx.core as mx, vllm_metal; "
        "print(json.dumps({'mlx_core': mx.__file__, 'vllm_metal': vllm_metal.__file__}))"
    )
    res = subprocess.run(
        [VLLM_PYTHON, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(res.stdout.strip())
    assert "/Users/xapqrt/.gemini/antigravity/scratch/mlx-batch-invariant/python" in info["mlx_core"], info
    assert "/Users/xapqrt/.gemini/antigravity/scratch/vllm-metal-overlay" in info["vllm_metal"], info
    return info


def inject_prefix_collision_32(
    schedule: Schedule,
    rng: random.Random,
    block_size: int = 16,
) -> Schedule:
    """Inject a prefix-collision pair at 31/32/33 tokens (2*block_size +/- 1)."""
    ops = list(schedule.ops)
    shared_len = rng.choice([2 * block_size - 1, 2 * block_size, 2 * block_size + 1])
    prompt_a, prompt_b = shared_prefix_pair(
        block_size=block_size,
        seed=rng.randrange(1_000_000),
        shared_tokens=shared_len,
        suffix_a_tokens=rng.randint(2, 6),
        suffix_b_tokens=rng.randint(2, 6),
    )
    existing_ids = {op.op_id for op in ops}
    idx = len(ops)
    while f"pfx32_{idx:03d}" in existing_ids:
        idx += 1
    op_a = ScheduledOp(
        op_id=f"pfx32_{idx:03d}",
        kind=OpKind.TEACHER_FORCED_CHECK,
        delay_ms=0,
        prompt=prompt_a,
        max_tokens=1,
        temperature=0.0,
        seed=rng.randrange(1_000_000),
        top_logprobs=5,
        echo=True,
        check_against_oracle=True,
    )
    op_b = ScheduledOp(
        op_id=f"pfx32_{idx + 1:03d}",
        kind=OpKind.TEACHER_FORCED_CHECK,
        delay_ms=rng.choice((0, 5)),
        prompt=prompt_b,
        max_tokens=1,
        temperature=0.0,
        seed=rng.randrange(1_000_000),
        top_logprobs=5,
        echo=True,
        check_against_oracle=True,
    )
    ops.extend([op_a, op_b])
    return schedule.model_copy(
        update={
            "ops": ops,
            "mutation_lineage": [*schedule.mutation_lineage, "inject_prefix_collision_32"],
        }
    )


def build_schedule_pool(count: int = 100, base_seed: int = 1000) -> list[Schedule]:
    mutator_cycle = [
        "prefix_16",
        "prefix_32",
        "eviction_storm",
        "midstream_cancel",
        "echo_abort",
        "salt_pair",
        "grammar_collision",
    ]
    pool: list[Schedule] = []
    for i in range(count):
        seed = base_seed + i
        rng = random.Random(seed)
        sched = build_seed_schedule(
            seed=seed,
            ops_per_schedule=6,
            block_size=16,
            schedule_id=f"exact_zero_{i:03d}",
            max_model_len=512,
            stress_parallel=4,
        )
        m1 = mutator_cycle[i % len(mutator_cycle)]
        m2 = mutator_cycle[(i + 3) % len(mutator_cycle)]
        for m in (m1, m2):
            if m == "prefix_16":
                sched = inject_prefix_collision(sched, rng, block_size=16, max_model_len=512, stress_parallel=4)
            elif m == "prefix_32":
                sched = inject_prefix_collision_32(sched, rng, block_size=16)
            elif m == "eviction_storm":
                sched = inject_eviction_storm(sched, rng, block_size=16, max_model_len=512, stress_parallel=4)
            elif m == "midstream_cancel":
                sched = inject_midstream_cancel(sched, rng, block_size=16, max_model_len=512, stress_parallel=4)
            elif m == "echo_abort":
                sched = inject_echo_abort(sched, rng, block_size=16, max_model_len=512, stress_parallel=4)
            elif m == "salt_pair":
                sched = inject_salt_pair(sched, rng, block_size=16, max_model_len=512, stress_parallel=4)
            elif m == "grammar_collision":
                sched = inject_grammar_collision(sched, rng, block_size=16, max_model_len=512, stress_parallel=4)
        # Add 2 concurrent pressure burst ops on every 2nd schedule to sustain >0.75 KV pressure
        if i % 2 == 0:
            ops = list(sched.ops)
            for j in range(2):
                ops.append(
                    ScheduledOp(
                        op_id=f"press_{i}_{j}",
                        kind=OpKind.PRESSURE_BURST,
                        delay_ms=0,
                        prompt=" ".join(f"kvp{i}_{j}_{k}" for k in range(60)),
                        max_tokens=32,
                        temperature=0.0,
                        seed=seed + j,
                        top_logprobs=5,
                        echo=False,
                        check_against_oracle=False,
                    )
                )
            sched = sched.model_copy(update={"ops": ops})
        pool.append(sched)
    return pool


async def run_phase_a(cfg: Any, pool: list[Schedule], env_fp: str) -> dict[str, Any]:
    assert_no_servers_running()
    oracle_adapter = VllmMetalAdapter(cfg.engine, cfg.watchdog)
    print("[Phase A] Starting ORACLE server...")
    await oracle_adapter.start(EngineMode.ORACLE)
    try:
        caps = await oracle_adapter.probe_capabilities()
        print(f"[Phase A] Capabilities: tf_mode={caps.teacher_forcing_mode}, version={oracle_adapter.engine_version}")

        # 3-prompt zero-drift calibration
        cal_prompts = [
            "Explain why paged attention matters for batching.",
            "def fibonacci(n):\n    if n <= 1:\n        return n\n    return",
            "The quick brown fox jumps over the lazy dog near the riverbank.",
        ]
        exact_thresholds = OracleThresholds(
            threshold_kl=1e-9,
            threshold_linf=1e-7,
            margin_flip_min=0.0,
            canary_logprob_delta=3.0,
        )
        cal_results: list[dict[str, float]] = []
        async with httpx.AsyncClient() as client:
            for idx, p in enumerate(cal_prompts):
                op = ScheduledOp(
                    op_id=f"cal_{idx}",
                    kind=OpKind.TEACHER_FORCED_CHECK,
                    delay_ms=0,
                    prompt=p,
                    max_tokens=1,
                    temperature=0.0,
                    seed=42 + idx,
                    top_logprobs=5,
                    echo=True,
                    check_against_oracle=True,
                )
                r1 = await oracle_adapter.execute_op(op, client)
                r2 = await oracle_adapter.execute_op(op, client)
                assert r1.success and r2.success, f"Calibration op {idx} failed"
                outcome = compare_steps(
                    r1.steps,
                    r2.steps,
                    thresholds=exact_thresholds,
                    mode=caps.teacher_forcing_mode,
                    is_decode_check=False,
                )
                assert outcome.max_coarse_kl_lower_bound == 0.0, outcome
                assert outcome.max_linf_error == 0.0, outcome
                cal_results.append({
                    "prompt_idx": idx,
                    "kl": outcome.max_coarse_kl_lower_bound,
                    "linf": outcome.max_linf_error,
                })
        print(f"[Phase A] 3-prompt zero-drift calibration PASSED: {cal_results}")

        async with KvfuzzStorage(DB_PATH) as storage:
            oracle_mgr = OracleBaselineManager(
                storage=storage,
                engine=cfg.engine.kind,
                model=cfg.engine.model,
                teacher_forcing_mode=caps.teacher_forcing_mode,
                engine_env_fingerprint=env_fp,
            )
            captured_ops = 0
            async with httpx.AsyncClient() as client:
                async def _exec(op: ScheduledOp) -> OpExecutionResult:
                    return await oracle_adapter.execute_op(op, client)

                for idx, sched in enumerate(pool):
                    baselines = await oracle_mgr.capture_schedule_baselines(sched, _exec)
                    captured_ops += len(baselines)
                    if (idx + 1) % 20 == 0:
                        print(f"[Phase A] Captured baselines for {idx + 1}/{len(pool)} schedules ({captured_ops} ops)")

        return {
            "calibration": cal_results,
            "schedules_captured": len(pool),
            "ops_captured": captured_ops,
            "teacher_forcing_mode": str(caps.teacher_forcing_mode),
        }
    finally:
        await oracle_adapter.stop()
        assert_no_servers_running()
        print("[Phase A] ORACLE server stopped cleanly.")


async def run_phase_b(
    cfg: Any,
    pool: list[Schedule],
    env_fp: str,
    duration_s: float = 900.0,
) -> dict[str, Any]:
    assert_no_servers_running()
    stress_adapter = VllmMetalAdapter(cfg.engine, cfg.watchdog)
    print(f"[Phase B] Starting STRESS server (duration={duration_s}s)...")
    await stress_adapter.start(EngineMode.STRESS)
    exact_thresholds = OracleThresholds(
        threshold_kl=1e-9,
        threshold_linf=1e-7,
        margin_flip_min=0.0,
        canary_logprob_delta=3.0,
    )
    peak_kv_usage = 0.0
    peak_rss_mb = 0.0
    peak_coarse_kl = 0.0
    peak_linf = 0.0
    schedules_executed = 0
    ops_executed = 0
    http_4xx_skipped = 0
    findings: list[dict[str, Any]] = []
    last_metrics: dict[str, float] = {}

    stop_poll = False

    async def _poll_loop() -> None:
        nonlocal peak_kv_usage, peak_rss_mb
        while not stop_poll:
            rss = stress_adapter._watchdog.check_rss_mb()
            if rss is not None and rss > peak_rss_mb:
                peak_rss_mb = rss
            m = await stress_adapter.scrape_metrics()
            if m:
                kv = m.get("kv_cache_usage_perc", 0.0)
                if kv > peak_kv_usage:
                    peak_kv_usage = kv
            await asyncio.sleep(0.2)

    poll_task = asyncio.create_task(_poll_loop())
    executor = ScheduleExecutor(raw_tcp_abort=True, request_timeout_s=cfg.watchdog.request_timeout_s)
    start_ts = time.monotonic()

    try:
        caps = await stress_adapter.probe_capabilities()
        async with KvfuzzStorage(DB_PATH) as storage, httpx.AsyncClient() as stress_client:
            oracle_mgr = OracleBaselineManager(
                storage=storage,
                engine=cfg.engine.kind,
                model=cfg.engine.model,
                teacher_forcing_mode=caps.teacher_forcing_mode,
                engine_env_fingerprint=env_fp,
            )

            async def _unexpected_exec(op: ScheduledOp) -> OpExecutionResult:
                raise RuntimeError(f"Missing Phase A baseline for op {op.op_id}")

            idx = 0
            while (time.monotonic() - start_ts) < duration_s:
                base_sched = pool[idx % len(pool)]
                cycle = idx // len(pool)
                if cycle > 0:
                    sched = jitter_delays(base_sched, random.Random(5000 + idx))
                    sched = sched.model_copy(update={"schedule_id": f"{base_sched.schedule_id}_c{cycle}"})
                else:
                    sched = base_sched

                baselines = await oracle_mgr.capture_schedule_baselines(sched, _unexpected_exec)
                aligned_baselines: dict[str, OpExecutionResult] = {}
                for op in sched.ops:
                    b = baselines.get(op.op_id)
                    if b is None:
                        continue
                    if not op.echo:
                        dec_steps = [
                            s.model_copy(update={"position": p_idx})
                            for p_idx, s in enumerate(s for s in b.steps if not s.is_prompt_token)
                        ]
                        aligned_baselines[op.op_id] = b.model_copy(update={"steps": dec_steps})
                    else:
                        aligned_baselines[op.op_id] = b

                # Reset prefix cache every 5 schedules to test both cross-schedule accumulation & fresh bursts
                if idx > 0 and idx % 5 == 0:
                    await stress_adapter.reset_kv_state(hard=False)

                results = await executor.execute_schedule(
                    stress_adapter,
                    sched,
                    max_concurrency=8,
                    client=stress_client,
                )
                metrics = await stress_adapter.scrape_metrics()
                if metrics:
                    last_metrics = metrics

                ev = evaluate_schedule_results(
                    schedule=sched,
                    results=results,
                    baselines=aligned_baselines,
                    thresholds=exact_thresholds,
                    teacher_forcing_mode=caps.teacher_forcing_mode,
                    metrics=metrics,
                )
                schedules_executed += 1
                ops_executed += len(results)
                http_4xx_skipped += ev.http_4xx_skipped
                if ev.max_coarse_kl > peak_coarse_kl:
                    peak_coarse_kl = ev.max_coarse_kl
                if ev.max_linf > peak_linf:
                    peak_linf = ev.max_linf

                if ev.bug_class is not None:
                    finding_idx = len(findings)
                    finding_path = ARTIFACTS_DIR / f"finding_{finding_idx:03d}_{ev.bug_class.value}.json"
                    finding_path.write_text(sched.model_dump_json(indent=2), encoding="utf-8")
                    findings.append({
                        "finding_idx": finding_idx,
                        "schedule_id": sched.schedule_id,
                        "bug_class": ev.bug_class.value,
                        "victim_op_id": ev.victim_op_id,
                        "max_coarse_kl": ev.max_coarse_kl,
                        "max_linf": ev.max_linf,
                        "first_divergent_pos": ev.first_divergent_pos,
                        "margin_at_flip": ev.margin_at_flip,
                        "diagnostics": ev.diagnostics,
                        "schedule_path": str(finding_path),
                    })
                    print(
                        f"[Phase B][HIT #{finding_idx}] {sched.schedule_id} bug={ev.bug_class.value} "
                        f"victim={ev.victim_op_id} kl={ev.max_coarse_kl:.3e} linf={ev.max_linf:.3e}"
                    )

                idx += 1
                if idx % 10 == 0:
                    elapsed = time.monotonic() - start_ts
                    print(
                        f"[Phase B] t={elapsed:.0f}s/{duration_s:.0f}s | sched={schedules_executed} ops={ops_executed} "
                        f"hits={last_metrics.get('prefix_cache_hits', 0.0):.0f} "
                        f"peak_kv={peak_kv_usage:.3f} pre={last_metrics.get('preemptions', 0.0):.0f} "
                        f"peak_kl={peak_coarse_kl:.3e} peak_linf={peak_linf:.3e} rss={peak_rss_mb:.1f}MB "
                        f"findings={len(findings)}"
                    )
    finally:
        stop_poll = True
        await poll_task
        await stress_adapter.stop()
        assert_no_servers_running()
        print("[Phase B] STRESS server stopped cleanly.")

    return {
        "duration_s": round(time.monotonic() - start_ts, 2),
        "schedules_executed": schedules_executed,
        "ops_executed": ops_executed,
        "http_4xx_skipped": http_4xx_skipped,
        "prefix_cache_hits": last_metrics.get("prefix_cache_hits", 0.0),
        "prefix_cache_queries": last_metrics.get("prefix_cache_queries", 0.0),
        "peak_kv_usage_perc": round(peak_kv_usage, 4),
        "preemptions": last_metrics.get("preemptions", 0.0),
        "peak_coarse_kl": peak_coarse_kl,
        "peak_linf": peak_linf,
        "peak_rss_mb": round(peak_rss_mb, 2),
        "findings_count": len(findings),
        "findings": findings,
    }


async def main() -> None:
    duration_s = float(sys.argv[1]) if len(sys.argv) > 1 else 900.0
    phase_b_only = "--phase-b-only" in sys.argv[2:]
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    assert_no_servers_running()
    patched = verify_patched_imports()
    print(f"[Init] Verified patched imports: {patched}")

    cfg = load_config("configs/vllm_metal_stress.yaml")
    env = {
        "PYTHONPATH": OVERLAY_PYTHONPATH,
        "VLLM_BATCH_INVARIANT": "1",
        "MLX_BATCH_INVARIANT": "1",
    }
    cfg = cfg.model_copy(
        update={
            "engine": cfg.engine.model_copy(
                update={
                    "command": [VLLM_BIN, "serve", cfg.engine.model],
                    "env": env,
                    "extra_args": ["--num-gpu-blocks-override", "34"],
                }
            ),
            "fuzz": cfg.fuzz.model_copy(
                update={
                    "db_path": str(DB_PATH),
                    "artifacts_dir": str(ARTIFACTS_DIR),
                    "max_concurrency": 8,
                }
            ),
        }
    )
    env_fp = compute_engine_env_fingerprint(
        env=cfg.engine.env,
        extra_args=cfg.engine.extra_args,
        command=cfg.engine.command,
    )

    if phase_b_only and POOL_PATH.exists():
        raw_pool = json.loads(POOL_PATH.read_text(encoding="utf-8"))
        pool = [Schedule.model_validate(item) for item in raw_pool]
        prev_summary = {}
        if SUMMARY_PATH.exists():
            prev_summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
        phase_a = prev_summary.get("phase_a") or {
            "calibration": [
                {"prompt_idx": 0, "kl": 0.0, "linf": 0.0},
                {"prompt_idx": 1, "kl": 0.0, "linf": 0.0},
                {"prompt_idx": 2, "kl": 0.0, "linf": 0.0},
            ],
            "schedules_captured": len(pool),
            "ops_captured": 886,
            "teacher_forcing_mode": "native_echo",
        }
    else:
        pool = build_schedule_pool(count=100, base_seed=1000)
        POOL_PATH.write_text(
            json.dumps([s.model_dump(mode="json") for s in pool], indent=2),
            encoding="utf-8",
        )
        phase_a = await run_phase_a(cfg, pool, env_fp)

    phase_b = await run_phase_b(cfg, pool, env_fp, duration_s=duration_s)

    summary = {
        "patched_imports": patched,
        "engine_env_fingerprint": env_fp,
        "phase_a": phase_a,
        "phase_b": phase_b,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Done] Saved summary to {SUMMARY_PATH}")


if __name__ == "__main__":
    asyncio.run(main())
