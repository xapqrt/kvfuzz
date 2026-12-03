"""Tests proving kvfuzz detects all 5/5 injected bug classes on mock_buggy."""

from __future__ import annotations

import random
import socket

import httpx
import pytest

from kvfuzz.config import EngineProfileConfig, FuzzConfig, KvfuzzConfig, OracleThresholds
from kvfuzz.engines.mock_buggy import ALL_BUG_MODES, MockBuggyAdapter
from kvfuzz.fuzzer.loop import ScheduleExecutor, evaluate_schedule_results
from kvfuzz.fuzzer.mutators import (
    inject_echo_abort,
    inject_grammar_collision,
)
from kvfuzz.fuzzer.prompts import (
    make_aligned_prompt,
    make_canary_prompt,
    make_probe_prompt,
    shared_prefix_pair,
)
from kvfuzz.oracle.canary import make_canary_token
from kvfuzz.schemas import BugClass, EngineKind, EngineMode, OpKind, Schedule, ScheduledOp


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.mark.asyncio
async def test_mock_buggy_detects_all_five_bug_classes() -> None:
    """Fuzzer + differential oracle must catch all 5/5 injected mock_buggy bug modes."""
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
        fuzz=FuzzConfig(seed=42, num_schedules=10, ops_per_schedule=8, max_concurrency=4),
    )

    oracle_adapter = MockBuggyAdapter(cfg.engine, cfg.watchdog)
    stress_adapter = MockBuggyAdapter(cfg.engine, cfg.watchdog)
    await oracle_adapter.start(EngineMode.ORACLE)
    await stress_adapter.start(EngineMode.STRESS)
    executor = ScheduleExecutor(raw_tcp_abort=True, request_timeout_s=15.0)

    try:
        caps = await stress_adapter.probe_capabilities()
        bs = cfg.engine.block_size

        bbc_a, bbc_b = shared_prefix_pair(block_size=bs, seed=1, shared_tokens=bs)
        schedules: dict[str, tuple[Schedule, set[BugClass]]] = {
            "block_boundary_corrupt": (
                Schedule(
                    schedule_id="t_bbc",
                    seed=1,
                    ops=[
                        ScheduledOp(
                            op_id="bbc_0",
                            kind=OpKind.TEACHER_FORCED_CHECK,
                            delay_ms=0,
                            prompt=bbc_a,
                            echo=True,
                            check_against_oracle=False,
                        ),
                        ScheduledOp(
                            op_id="bbc_1",
                            kind=OpKind.TEACHER_FORCED_CHECK,
                            delay_ms=20,
                            prompt=bbc_b,
                            echo=True,
                            check_against_oracle=True,
                        ),
                    ],
                ),
                {BugClass.COARSE_KL_DRIFT, BugClass.LINF_LOGPROB_DRIFT},
            ),
            "cancel_nan_poison": (
                inject_echo_abort(
                    Schedule(schedule_id="t_cnp", seed=2, ops=[]),
                    random.Random(2),
                    block_size=bs,
                ),
                {BugClass.NAN_OR_INF_LOGPROB},
            ),
            "canary_bleed": (
                Schedule(
                    schedule_id="t_cb",
                    seed=3,
                    ops=[
                        ScheduledOp(
                            op_id="cb_write",
                            kind=OpKind.CANARY_WRITE,
                            delay_ms=0,
                            prompt=make_canary_prompt(
                                make_canary_token(seed=3),
                                block_size=bs,
                                seed=3,
                            ),
                            max_tokens=1,
                            canary_token=make_canary_token(seed=3),
                            check_against_oracle=False,
                        ),
                        *[
                            ScheduledOp(
                                op_id=f"cb_fill_{i}",
                                kind=OpKind.PRESSURE_BURST,
                                delay_ms=30,
                                prompt=make_aligned_prompt(bs, seed=100 + i),
                                max_tokens=1,
                                check_against_oracle=False,
                            )
                            for i in range(3)
                        ],
                        ScheduledOp(
                            op_id="cb_probe",
                            kind=OpKind.CANARY_PROBE,
                            delay_ms=70,
                            prompt=make_probe_prompt(block_size=bs, seed=3),
                            max_tokens=1,
                            canary_token=make_canary_token(seed=3),
                            check_against_oracle=False,
                        ),
                    ],
                ),
                {BugClass.CROSS_REQUEST_CANARY_LEAK},
            ),
            "batch_overlap_race": (
                Schedule(
                    schedule_id="t_bor",
                    seed=4,
                    ops=[
                        ScheduledOp(
                            op_id="bor_0",
                            kind=OpKind.DECODE_CHECK,
                            delay_ms=0,
                            prompt=make_aligned_prompt(bs, seed=10),
                            max_tokens=1,
                            check_against_oracle=True,
                        ),
                        ScheduledOp(
                            op_id="bor_1",
                            kind=OpKind.DECODE_CHECK,
                            delay_ms=0,
                            prompt=make_aligned_prompt(bs, seed=11),
                            max_tokens=1,
                            check_against_oracle=True,
                        ),
                    ],
                ),
                {BugClass.HIGH_MARGIN_ARGMAX_FLIP, BugClass.COARSE_KL_DRIFT},
            ),
            "grammar_desync": (
                inject_grammar_collision(
                    Schedule(schedule_id="t_gd", seed=5, ops=[]),
                    random.Random(5),
                    block_size=bs,
                ),
                {BugClass.GRAMMAR_VIOLATION},
            ),
        }

        detected_count = 0
        async with httpx.AsyncClient() as oracle_client:
            for mode_name in ALL_BUG_MODES:
                await stress_adapter.set_bug_modes(
                    {m: (m == mode_name) for m in ALL_BUG_MODES},
                    mode=EngineMode.STRESS,
                )
                await stress_adapter.reset_state()
                sched, expected_classes = schedules[mode_name]
                baselines = {}
                for op in sched.ops:
                    if op.check_against_oracle:
                        baselines[op.op_id] = await oracle_adapter.execute_op(op, oracle_client)

                results = await executor.execute_schedule(
                    stress_adapter,
                    sched,
                    max_concurrency=4,
                )
                ev = evaluate_schedule_results(
                    schedule=sched,
                    results=results,
                    baselines=baselines,
                    thresholds=cfg.oracle,
                    teacher_forcing_mode=caps.teacher_forcing_mode,
                )
                assert ev.bug_class in expected_classes, (
                    f"{mode_name} produced {ev.bug_class}, expected one of {expected_classes}"
                )
                detected_count += 1

        assert detected_count == 5
    finally:
        await stress_adapter.stop()
        await oracle_adapter.stop()
