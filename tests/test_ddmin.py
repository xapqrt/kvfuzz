"""Tests for the 4-pass timing-aware concurrent schedule minimizer."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from kvfuzz.config import EngineProfileConfig, FuzzConfig, KvfuzzConfig, OracleThresholds
from kvfuzz.engines.base import EngineAdapter
from kvfuzz.engines.mock_buggy import ALL_BUG_MODES, MockBuggyAdapter
from kvfuzz.fuzzer.coverage import extract_transition_key
from kvfuzz.fuzzer.loop import ScheduleEvaluation, ScheduleExecutor
from kvfuzz.fuzzer.prompts import make_aligned_prompt, shared_prefix_pair
from kvfuzz.minimizer.ddmin import ScheduleMinimizer
from kvfuzz.minimizer.exporter import export_bug_report
from kvfuzz.schemas import (
    BugClass,
    EngineCapabilities,
    EngineKind,
    EngineMode,
    OpExecutionResult,
    OpKind,
    Schedule,
    ScheduledOp,
    TeacherForcingMode,
    TimingClassification,
    TokenLogprobStep,
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.mark.asyncio
async def test_ddmin_shrinks_sequential_and_concurrent_schedules() -> None:
    """Verify 30-op sequential bug -> <=3 ops + SEQUENTIAL_STATE_BUG,
    and 24-op concurrent race -> <=3 ops + CONCURRENT_RACE with 0ms barrier launch.
    """
    oracle_port = _free_port()
    stress_port = _free_port()
    cfg = KvfuzzConfig(
        engine=EngineProfileConfig(
            kind=EngineKind.MOCK_BUGGY,
            model="mock-tiny-lm",
            oracle_port=oracle_port,
            stress_port=stress_port,
            block_size=16,
        ),
        oracle=OracleThresholds(),
        fuzz=FuzzConfig(
            seed=42,
            max_concurrency=4,
            repro_trials=3,
            minimize_repro_trials=1,
        ),
    )

    oracle_adapter = MockBuggyAdapter(cfg.engine, cfg.watchdog)
    stress_adapter = MockBuggyAdapter(cfg.engine, cfg.watchdog)
    await oracle_adapter.start(EngineMode.ORACLE)
    await stress_adapter.start(EngineMode.STRESS)
    executor = ScheduleExecutor(raw_tcp_abort=True, request_timeout_s=15.0)
    minimizer = ScheduleMinimizer(
        config=cfg,
        oracle_adapter=oracle_adapter,
        stress_adapter=stress_adapter,
        executor=executor,
    )

    try:
        # 1. 30-op noisy block_boundary_corrupt -> <=3 ops + SEQUENTIAL_STATE_BUG
        await stress_adapter.set_bug_modes(
            {m: (m == "block_boundary_corrupt") for m in ALL_BUG_MODES},
            mode=EngineMode.STRESS,
        )
        prompt_a, prompt_b = shared_prefix_pair(
            block_size=16,
            seed=100,
            shared_tokens=16,
            suffix_a_tokens=12,
            suffix_b_tokens=12,
        )
        noisy_ops_30: list[ScheduledOp] = [
            ScheduledOp(
                op_id=f"noise_{i}",
                kind=OpKind.DECODE_CHECK,
                delay_ms=(i % 3) * 5,
                prompt=make_aligned_prompt(10, seed=200 + i),
                max_tokens=1,
                check_against_oracle=False,
            )
            for i in range(14)
        ]
        noisy_ops_30.append(
            ScheduledOp(
                op_id="bbc_seed",
                kind=OpKind.TEACHER_FORCED_CHECK,
                delay_ms=10,
                prompt=prompt_a,
                echo=True,
                check_against_oracle=False,
            )
        )
        for i in range(14, 28):
            noisy_ops_30.append(
                ScheduledOp(
                    op_id=f"noise_{i}",
                    kind=OpKind.DECODE_CHECK,
                    delay_ms=(i % 2) * 5,
                    prompt=make_aligned_prompt(11, seed=300 + i),
                    max_tokens=1,
                    check_against_oracle=False,
                )
            )
        noisy_ops_30.append(
            ScheduledOp(
                op_id="bbc_victim",
                kind=OpKind.TEACHER_FORCED_CHECK,
                delay_ms=15,
                prompt=prompt_b,
                echo=True,
                check_against_oracle=True,
            )
        )
        assert len(noisy_ops_30) == 30
        sched_30 = Schedule(schedule_id="noisy_30", seed=1, ops=noisy_ops_30)

        rep_seq = await minimizer.minimize(
            sched_30,
            BugClass.LINF_LOGPROB_DRIFT,
            victim_op_id="bbc_victim",
        )
        assert rep_seq is not None
        assert rep_seq.timing_class == TimingClassification.SEQUENTIAL_STATE_BUG
        assert rep_seq.minimized_op_count <= 3
        assert any(op.op_id == "bbc_victim" for op in rep_seq.minimized_schedule.ops)

        # 2. 24-op noisy batch_overlap_race -> <=3 ops + CONCURRENT_RACE with 0ms barrier launch
        await stress_adapter.set_bug_modes(
            {m: (m == "batch_overlap_race") for m in ALL_BUG_MODES},
            mode=EngineMode.STRESS,
        )
        noisy_ops_24: list[ScheduledOp] = [
            ScheduledOp(
                op_id=f"rnoise_{i}",
                kind=OpKind.DECODE_CHECK,
                delay_ms=5 + (i % 4) * 5,
                prompt=make_aligned_prompt(16, seed=400 + i),
                max_tokens=1,
                check_against_oracle=False,
            )
            for i in range(22)
        ]
        noisy_ops_24.insert(
            5,
            ScheduledOp(
                op_id="race_partner",
                kind=OpKind.DECODE_CHECK,
                delay_ms=0,
                prompt=make_aligned_prompt(16, seed=501),
                max_tokens=1,
                check_against_oracle=False,
            ),
        )
        noisy_ops_24.insert(
            18,
            ScheduledOp(
                op_id="race_victim",
                kind=OpKind.DECODE_CHECK,
                delay_ms=0,
                prompt=make_aligned_prompt(16, seed=502),
                max_tokens=1,
                check_against_oracle=True,
            ),
        )
        assert len(noisy_ops_24) == 24
        sched_24 = Schedule(schedule_id="noisy_24", seed=2, ops=noisy_ops_24)

        rep_race = await minimizer.minimize(
            sched_24,
            BugClass.HIGH_MARGIN_ARGMAX_FLIP,
            victim_op_id="race_victim",
        )
        assert rep_race is not None
        assert rep_race.timing_class == TimingClassification.CONCURRENT_RACE
        assert rep_race.minimized_op_count <= 3
        assert all(op.delay_ms == 0 for op in rep_race.minimized_schedule.ops)
        assert any(op.op_id == "race_victim" for op in rep_race.minimized_schedule.ops)

        # 3. 0/3 reproduction aborts and returns None
        await stress_adapter.set_bug_modes(
            {m: False for m in ALL_BUG_MODES},
            mode=EngineMode.STRESS,
        )
        aborted = await minimizer.minimize(
            sched_24,
            BugClass.HIGH_MARGIN_ARGMAX_FLIP,
            victim_op_id="race_victim",
        )
        assert aborted is None
    finally:
        await stress_adapter.stop()
        await oracle_adapter.stop()


@pytest.mark.asyncio
async def test_ddmin_sticky_state_keeps_poison_and_victim_and_passes_cold_repro(
    tmp_path: Path,
) -> None:
    """Sticky cancel_nan_poison (poison_op + victim_op in 12 distractors) must not collapse
    to 1 op, must pass Pass 5 cold verification (3/3), and exported repro_<id>.py must exit 1
    against a brand-new cold mock_buggy server with PYTHONPATH=''.
    """
    oracle_port = _free_port()
    stress_port = _free_port()
    cfg = KvfuzzConfig(
        engine=EngineProfileConfig(
            kind=EngineKind.MOCK_BUGGY,
            model="mock-tiny-lm",
            oracle_port=oracle_port,
            stress_port=stress_port,
            block_size=16,
        ),
        oracle=OracleThresholds(),
        fuzz=FuzzConfig(
            seed=99,
            max_concurrency=4,
            repro_trials=3,
            minimize_repro_trials=1,
        ),
    )

    oracle_adapter = MockBuggyAdapter(cfg.engine, cfg.watchdog)
    stress_adapter = MockBuggyAdapter(cfg.engine, cfg.watchdog)
    await oracle_adapter.start(EngineMode.ORACLE)
    await stress_adapter.start(EngineMode.STRESS)
    executor = ScheduleExecutor(raw_tcp_abort=True, request_timeout_s=15.0)
    minimizer = ScheduleMinimizer(
        config=cfg,
        oracle_adapter=oracle_adapter,
        stress_adapter=stress_adapter,
        executor=executor,
    )

    cold_port = _free_port()
    cold_cfg = EngineProfileConfig(
        kind=EngineKind.MOCK_BUGGY,
        model="mock-tiny-lm",
        oracle_port=_free_port(),
        stress_port=cold_port,
        block_size=16,
    )
    cold_adapter = MockBuggyAdapter(cold_cfg, cfg.watchdog)

    try:
        await stress_adapter.set_bug_modes(
            {m: (m == "cancel_nan_poison") for m in ALL_BUG_MODES},
            mode=EngineMode.STRESS,
        )

        ops: list[ScheduledOp] = [
            ScheduledOp(
                op_id=f"distractor_{i}",
                kind=OpKind.DECODE_CHECK,
                delay_ms=(i % 4) * 5,
                prompt=make_aligned_prompt(10, seed=1000 + i),
                max_tokens=1,
                check_against_oracle=False,
            )
            for i in range(10)
        ]
        ops.append(
            ScheduledOp(
                op_id="poison_op",
                kind=OpKind.STREAM_CANCEL,
                delay_ms=100,
                prompt=make_aligned_prompt(16, seed=1100),
                max_tokens=16,
                cancel_after_chunks=2,
                check_against_oracle=False,
            )
        )
        ops.append(
            ScheduledOp(
                op_id="victim_op",
                kind=OpKind.DECODE_CHECK,
                delay_ms=200,
                prompt=make_aligned_prompt(16, seed=1200),
                max_tokens=1,
                check_against_oracle=True,
            )
        )
        for i in range(10, 12):
            ops.append(
                ScheduledOp(
                    op_id=f"distractor_{i}",
                    kind=OpKind.DECODE_CHECK,
                    delay_ms=250 + (i - 10) * 5,
                    prompt=make_aligned_prompt(10, seed=1000 + i),
                    max_tokens=1,
                    check_against_oracle=False,
                )
            )
        assert len(ops) == 14
        sched = Schedule(schedule_id="sticky_14", seed=99, ops=ops)

        rep = await minimizer.minimize(
            sched,
            BugClass.NAN_OR_INF_LOGPROB,
            victim_op_id="victim_op",
        )
        assert rep is not None
        assert rep.timing_class == TimingClassification.SEQUENTIAL_STATE_BUG
        assert rep.minimized_op_count == 2
        assert {op.op_id for op in rep.minimized_schedule.ops} == {"poison_op", "victim_op"}
        assert rep.diagnostics["cold_hits"] == 3
        assert rep.diagnostics["cold_trials"] == 3
        assert rep.diagnostics["cold_repro_rate"] == 1.0
        assert rep.repro_rate == 1.0

        repro_path, issue_path = export_bug_report(
            rep,
            output_dir=tmp_path,
            default_base_url=cold_adapter.base_url,
        )
        assert repro_path.exists()
        assert issue_path.exists()
        assert "Cold-Start Repro Rate" in issue_path.read_text(encoding="utf-8")

        # Run against a brand-new cold mock_buggy server with PYTHONPATH=""
        await cold_adapter.start(EngineMode.STRESS)
        await cold_adapter.set_bug_modes(
            {m: (m == "cancel_nan_poison") for m in ALL_BUG_MODES},
            mode=EngineMode.STRESS,
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = ""
        proc_fail = subprocess.run(
            [sys.executable, str(repro_path), "--base-url", cold_adapter.base_url],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_fail.returncode == 1, proc_fail.stdout + proc_fail.stderr

        # Disable bug -> exits 0
        await cold_adapter.set_bug_modes(
            {m: False for m in ALL_BUG_MODES},
            mode=EngineMode.STRESS,
        )
        proc_ok = subprocess.run(
            [sys.executable, str(repro_path), "--base-url", cold_adapter.base_url],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_ok.returncode == 0, proc_ok.stdout + proc_ok.stderr
    finally:
        await cold_adapter.stop()
        await stress_adapter.stop()
        await oracle_adapter.stop()


def test_ddmin_signature_preservation_checks() -> None:
    """_matches_signature enforces bug_class, >=0.5*KL (or Linf below KL threshold), and pos±2."""
    cfg = KvfuzzConfig(
        engine=EngineProfileConfig(kind=EngineKind.MOCK_BUGGY, model="mock"),
        oracle=OracleThresholds(threshold_kl=0.05, threshold_linf=0.40),
    )
    adapter = MockBuggyAdapter(cfg.engine, cfg.watchdog)
    minimizer = ScheduleMinimizer(config=cfg, oracle_adapter=adapter, stress_adapter=adapter)
    sched = Schedule(
        schedule_id="s",
        seed=1,
        ops=[ScheduledOp(op_id="op0", kind=OpKind.DECODE_CHECK, prompt="hi")],
    )
    tk = extract_transition_key(sched, [])

    orig_kl = ScheduleEvaluation(
        schedule=sched,
        results=[],
        transition_key=tk,
        max_coarse_kl=0.40,
        max_linf=0.20,
        bug_class=BugClass.COARSE_KL_DRIFT,
        victim_op_id="op0",
        first_divergent_pos=5,
    )
    # Valid match: KL >= 0.20, pos within ±2
    good = orig_kl.model_copy(update={"max_coarse_kl": 0.25, "first_divergent_pos": 7})
    assert minimizer._matches_signature(good, BugClass.COARSE_KL_DRIFT, orig_kl) is True

    # Reject: KL dropped below 0.5 * orig_kl
    weak_kl = orig_kl.model_copy(update={"max_coarse_kl": 0.19})
    assert minimizer._matches_signature(weak_kl, BugClass.COARSE_KL_DRIFT, orig_kl) is False

    # Reject: first_divergent_pos shifted by > 2
    shifted_pos = orig_kl.model_copy(update={"first_divergent_pos": 8})
    assert minimizer._matches_signature(shifted_pos, BugClass.COARSE_KL_DRIFT, orig_kl) is False

    # Reject: different bug_class
    wrong_class = orig_kl.model_copy(update={"bug_class": BugClass.LINF_LOGPROB_DRIFT})
    assert minimizer._matches_signature(wrong_class, BugClass.COARSE_KL_DRIFT, orig_kl) is False

    # When orig_kl < threshold_kl, Linf >= 0.5 * orig_linf is checked instead
    orig_linf = ScheduleEvaluation(
        schedule=sched,
        results=[],
        transition_key=tk,
        max_coarse_kl=0.01,
        max_linf=0.80,
        bug_class=BugClass.LINF_LOGPROB_DRIFT,
        victim_op_id="op0",
        first_divergent_pos=2,
    )
    good_linf = orig_linf.model_copy(update={"max_linf": 0.45, "first_divergent_pos": 0})
    bad_linf = orig_linf.model_copy(update={"max_linf": 0.35})
    assert minimizer._matches_signature(good_linf, BugClass.LINF_LOGPROB_DRIFT, orig_linf) is True
    assert minimizer._matches_signature(bad_linf, BugClass.LINF_LOGPROB_DRIFT, orig_linf) is False


@pytest.mark.asyncio
async def test_ddmin_classifies_single_op_cold_repro_as_stateless_single_op() -> None:
    """A 1-op cold reproducer must be classified STATELESS_SINGLE_OP, never SEQUENTIAL_STATE_BUG."""

    class _StaticBugAdapter(EngineAdapter):
        def __init__(self, *, buggy: bool) -> None:
            self._buggy = buggy

        @property
        def engine_version(self) -> str:
            return "test-1.0"

        @property
        def base_url(self) -> str:
            return "http://127.0.0.1:0"

        def build_launch_command(self, mode: EngineMode) -> list[str]:
            return []

        async def start(self, mode: EngineMode) -> None:
            return None

        async def stop(self) -> None:
            return None

        async def reset_state(self) -> None:
            return None

        async def reset_kv_state(self, hard: bool = False) -> None:
            return None

        async def probe_capabilities(self) -> EngineCapabilities:
            return EngineCapabilities(
                supports_echo_logprobs=True,
                supports_cache_salt=False,
                supports_json_schema=False,
                supports_metrics_endpoint=False,
                teacher_forcing_mode=TeacherForcingMode.NATIVE_ECHO,
            )

        async def execute_op(self, op: ScheduledOp, client: object) -> OpExecutionResult:
            if op.op_id == "victim" and self._buggy:
                return OpExecutionResult(
                    op_id=op.op_id,
                    kind=op.kind,
                    success=True,
                    text="bad",
                    steps=[
                        TokenLogprobStep(
                            position=0,
                            token="bad",
                            logprob=-0.2,
                            top_logprobs={"bad": -0.2, "ok": -2.0},
                            is_prompt_token=False,
                        )
                    ],
                )
            return OpExecutionResult(
                op_id=op.op_id,
                kind=op.kind,
                success=True,
                text="ok",
                steps=[
                    TokenLogprobStep(
                        position=0,
                        token="ok",
                        logprob=-0.1,
                        top_logprobs={"ok": -0.1, "bad": -3.0},
                        is_prompt_token=False,
                    )
                ],
            )

        async def scrape_metrics(self) -> dict[str, object]:
            return {}

    cfg = KvfuzzConfig(
        engine=EngineProfileConfig(kind=EngineKind.MOCK_BUGGY, model="mock"),
        fuzz=FuzzConfig(repro_trials=3, minimize_repro_trials=1),
    )
    minimizer = ScheduleMinimizer(
        config=cfg,
        oracle_adapter=_StaticBugAdapter(buggy=False),
        stress_adapter=_StaticBugAdapter(buggy=True),
    )
    sched = Schedule(
        schedule_id="stateless_sched",
        seed=1,
        ops=[
            ScheduledOp(
                op_id="noise",
                kind=OpKind.DECODE_CHECK,
                delay_ms=10,
                prompt="alpha beta gamma",
                check_against_oracle=False,
            ),
            ScheduledOp(
                op_id="victim",
                kind=OpKind.DECODE_CHECK,
                delay_ms=20,
                prompt="one two three",
                check_against_oracle=True,
            ),
        ],
    )
    rep = await minimizer.minimize(
        sched,
        BugClass.HIGH_MARGIN_ARGMAX_FLIP,
        victim_op_id="victim",
    )
    assert rep is not None
    assert rep.minimized_op_count == 1
    assert rep.timing_class == TimingClassification.STATELESS_SINGLE_OP
    assert rep.repro_rate == 1.0
