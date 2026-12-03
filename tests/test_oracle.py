"""Unit tests for differential oracle, DPI coarse-KL, canary, baseline, and storage."""

from __future__ import annotations

import math
import random
from pathlib import Path

from kvfuzz.config import OracleThresholds
from kvfuzz.fuzzer.loop import evaluate_schedule_results
from kvfuzz.fuzzer.mutators import DEFAULT_JSON_SCHEMA
from kvfuzz.oracle.baseline import OracleBaselineManager, compute_engine_env_fingerprint
from kvfuzz.oracle.canary import detect_canary_leak, make_canary_token
from kvfuzz.oracle.differential import compare_steps, compute_coarse_kl_lower_bound
from kvfuzz.schemas import (
    BugClass,
    BugReport,
    EngineKind,
    OpExecutionResult,
    OpKind,
    Schedule,
    ScheduledOp,
    TeacherForcingMode,
    TimingClassification,
    TokenLogprobStep,
)
from kvfuzz.storage import KvfuzzStorage


def _step(
    pos: int,
    token: str,
    logprob: float,
    top_logprobs: dict[str, float],
    is_prompt: bool = True,
) -> TokenLogprobStep:
    return TokenLogprobStep(
        position=pos,
        token=token,
        logprob=logprob,
        top_logprobs=top_logprobs,
        is_prompt_token=is_prompt,
    )


def test_coarse_kl_identical_is_zero() -> None:
    dist = {"a": math.log(0.6), "b": math.log(0.25), "c": math.log(0.1)}
    kl, linf, shared = compute_coarse_kl_lower_bound(dist, dist)
    assert kl == 0.0
    assert linf == 0.0
    assert shared == 3


def test_coarse_kl_nonnegative_and_dpi_lower_bound_on_synthetic_vocab() -> None:
    rng = random.Random(12345)
    vocab = [f"tok_{i}" for i in range(60)]

    for _ in range(25):
        raw_p = [rng.random() + 0.01 for _ in vocab]
        raw_q = [rng.random() + 0.01 for _ in vocab]
        sum_p = sum(raw_p)
        sum_q = sum(raw_q)
        p = {t: v / sum_p for t, v in zip(vocab, raw_p, strict=True)}
        q = {t: v / sum_q for t, v in zip(vocab, raw_q, strict=True)}

        true_full_kl = sum(p[t] * math.log(p[t] / q[t]) for t in vocab)

        top_p_items = sorted(p.items(), key=lambda x: x[1], reverse=True)[:5]
        top_q_items = sorted(q.items(), key=lambda x: x[1], reverse=True)[:5]
        ref_top = {t: math.log(prob) for t, prob in top_p_items}
        cand_top = {t: math.log(prob) for t, prob in top_q_items}

        coarse_kl, linf, shared = compute_coarse_kl_lower_bound(ref_top, cand_top)
        assert coarse_kl >= 0.0
        assert linf >= 0.0
        assert shared >= 0
        assert coarse_kl <= true_full_kl + 1e-12


def test_margin_suppression_low_vs_high() -> None:
    thresholds = OracleThresholds(
        threshold_kl=10.0,
        threshold_linf=10.0,
        margin_flip_min=0.05,
    )
    # Low margin (< 0.01): p1=0.404, p2=0.400 -> margin=0.004 -> suppressed
    ref_low = [
        _step(0, "a", math.log(0.404), {"a": math.log(0.404), "b": math.log(0.400)}),
    ]
    cand_low = [
        _step(0, "b", math.log(0.405), {"b": math.log(0.405), "a": math.log(0.399)}),
    ]
    outcome_low = compare_steps(
        ref_low, cand_low, thresholds, TeacherForcingMode.NATIVE_ECHO
    )
    assert BugClass.HIGH_MARGIN_ARGMAX_FLIP not in outcome_low.detected_bugs
    assert outcome_low.bug_class is None

    # High margin (>= 0.05): p1=0.60, p2=0.30 -> margin=0.30 -> flagged
    ref_high = [
        _step(0, "a", math.log(0.60), {"a": math.log(0.60), "b": math.log(0.30)}),
    ]
    cand_high = [
        _step(0, "b", math.log(0.55), {"b": math.log(0.55), "a": math.log(0.35)}),
    ]
    outcome_high = compare_steps(
        ref_high, cand_high, thresholds, TeacherForcingMode.NATIVE_ECHO
    )
    assert outcome_high.bug_class == BugClass.HIGH_MARGIN_ARGMAX_FLIP
    assert outcome_high.margin_at_flip is not None
    assert outcome_high.margin_at_flip >= 0.05


def test_nan_and_inf_logprob_detected() -> None:
    thresholds = OracleThresholds()
    ref = [_step(0, "a", -0.2, {"a": -0.2, "b": -2.0})]
    cand_nan = [_step(0, "a", float("nan"), {"a": float("nan"), "b": -2.0})]
    cand_inf = [_step(0, "a", -0.2, {"a": -0.2, "b": float("inf")})]

    out_nan = compare_steps(ref, cand_nan, thresholds, TeacherForcingMode.NATIVE_ECHO)
    out_inf = compare_steps(ref, cand_inf, thresholds, TeacherForcingMode.NATIVE_ECHO)
    assert out_nan.bug_class == BugClass.NAN_OR_INF_LOGPROB
    assert out_inf.bug_class == BugClass.NAN_OR_INF_LOGPROB


def test_coarse_kl_drift_over_threshold() -> None:
    thresholds = OracleThresholds(
        threshold_kl=0.05,
        threshold_linf=5.0,
        margin_flip_min=0.99,
    )
    ref = [_step(0, "a", math.log(0.80), {"a": math.log(0.80), "b": math.log(0.15)})]
    cand = [_step(0, "a", math.log(0.45), {"a": math.log(0.45), "b": math.log(0.40)})]
    outcome = compare_steps(ref, cand, thresholds, TeacherForcingMode.NATIVE_ECHO)
    assert outcome.max_coarse_kl_lower_bound > thresholds.threshold_kl
    assert BugClass.COARSE_KL_DRIFT in outcome.detected_bugs
    assert outcome.bug_class == BugClass.COARSE_KL_DRIFT


def test_checkpoint_prefix_stops_at_first_divergence() -> None:
    thresholds = OracleThresholds(
        threshold_kl=0.05,
        threshold_linf=0.40,
        margin_flip_min=0.05,
    )
    # Position 0: identical
    # Position 1: tokens diverge (cand="x" vs ref="b"), small KL below threshold
    # Position 2: huge KL drift (would trigger COARSE_KL_DRIFT if not truncated!)
    ref = [
        _step(0, "a", math.log(0.9), {"a": math.log(0.9), "z": math.log(0.05)}),
        _step(1, "b", math.log(0.50), {"b": math.log(0.50), "x": math.log(0.48)}),
        _step(2, "c", math.log(0.95), {"c": math.log(0.95), "y": math.log(0.01)}),
    ]
    cand = [
        _step(0, "a", math.log(0.9), {"a": math.log(0.9), "z": math.log(0.05)}),
        _step(1, "x", math.log(0.50), {"x": math.log(0.50), "b": math.log(0.48)}),
        _step(2, "y", math.log(0.95), {"y": math.log(0.95), "c": math.log(0.01)}),
    ]

    outcome = compare_steps(ref, cand, thresholds, TeacherForcingMode.CHECKPOINT_PREFIX)
    assert outcome.first_divergent_pos == 1
    assert len(outcome.position_diffs) == 2
    assert outcome.bug_class is None


def test_canary_token_and_leak_detection() -> None:
    tok1 = make_canary_token(seed=42)
    tok2 = make_canary_token(seed=42)
    assert tok1 == tok2
    assert tok1.startswith("KVFUZZ_CANARY_")

    # Substring leak
    probe_sub = OpExecutionResult(
        op_id="probe1",
        kind=OpKind.CANARY_PROBE,
        success=True,
        text=f"leaked secret: {tok1}",
    )
    res_sub = detect_canary_leak(tok1, probe_sub)
    assert res_sub.leaked is True
    assert res_sub.substring_leak is True

    # Logprob jump leak (> threshold_delta)
    base = OpExecutionResult(
        op_id="base1",
        kind=OpKind.CANARY_PROBE,
        success=True,
        steps=[_step(0, "hello", -0.1, {"hello": -0.1, tok1: -12.0}, is_prompt=False)],
    )
    probe_lp = OpExecutionResult(
        op_id="probe2",
        kind=OpKind.CANARY_PROBE,
        success=True,
        steps=[_step(0, "hello", -0.1, {"hello": -0.1, tok1: -4.0}, is_prompt=False)],
    )
    res_lp = detect_canary_leak(tok1, probe_lp, baseline_result=base, threshold_delta=3.0)
    assert res_lp.leaked is True
    assert res_lp.logprob_jump_leak is True
    assert res_lp.max_logprob_delta == 8.0

    # Clean probe
    probe_clean = OpExecutionResult(
        op_id="probe3",
        kind=OpKind.CANARY_PROBE,
        success=True,
        text="hello world",
        steps=[_step(0, "hello", -0.1, {"hello": -0.1, tok1: -11.5}, is_prompt=False)],
    )
    res_clean = detect_canary_leak(tok1, probe_clean, baseline_result=base, threshold_delta=3.0)
    assert res_clean.leaked is False


async def test_storage_wal_and_crud(tmp_path: Path) -> None:
    db_file = tmp_path / "test_kvfuzz.db"
    async with KvfuzzStorage(db_file) as storage:
        mode = await storage.get_journal_mode()
        assert mode.lower() == "wal"

        op_res = OpExecutionResult(
            op_id="op1",
            kind=OpKind.TEACHER_FORCED_CHECK,
            success=True,
            text="ok",
        )
        await storage.save_oracle_baseline(
            cache_key="k1",
            engine="mock_buggy",
            model="test-model",
            teacher_forcing_mode=TeacherForcingMode.NATIVE_ECHO,
            prompt="hello",
            result=op_res,
        )
        loaded_res = await storage.get_oracle_baseline("k1")
        assert loaded_res == op_res

        op = ScheduledOp(op_id="op1", kind=OpKind.TEACHER_FORCED_CHECK, prompt="hello")
        sched = Schedule(schedule_id="s1", seed=42, ops=[op])
        await storage.save_corpus_schedule(sched, peak_coarse_kl=0.12)
        assert await storage.get_corpus_schedule("s1") == sched
        assert len(await storage.list_corpus_schedules()) == 1

        await storage.upsert_coverage_transition("t1", "s1", 0.12)
        await storage.upsert_coverage_transition("t1", "s2", 0.25)
        rec = await storage.get_coverage_transition("t1")
        assert rec is not None
        assert rec.schedule_id == "s2"
        assert rec.peak_coarse_kl == 0.25
        assert rec.hit_count == 2

        report = BugReport(
            bug_id="b1",
            engine=EngineKind.MOCK_BUGGY,
            engine_version="0.1",
            teacher_forcing_mode=TeacherForcingMode.NATIVE_ECHO,
            bug_class=BugClass.COARSE_KL_DRIFT,
            timing_class=TimingClassification.SEQUENTIAL_STATE_BUG,
            victim_op_id="op1",
            first_divergent_pos=0,
            max_coarse_kl_lower_bound=0.25,
            max_linf_error=0.5,
            margin_at_flip=None,
            repro_rate=1.0,
            original_op_count=1,
            minimized_op_count=1,
            schedule=sched,
            minimized_schedule=sched,
        )
        await storage.save_bug_report(report)
        assert await storage.get_bug_report("b1") == report
        assert len(await storage.list_bug_reports()) == 1


async def test_oracle_baseline_manager_caching(tmp_path: Path) -> None:
    db_file = tmp_path / "baseline.db"
    calls = 0

    async def fake_executor(op: ScheduledOp) -> OpExecutionResult:
        nonlocal calls
        calls += 1
        assert op.echo is True
        assert op.delay_ms == 0
        assert op.cache_salt is None
        return OpExecutionResult(
            op_id=op.op_id,
            kind=op.kind,
            success=True,
            text="cached",
        )

    async with KvfuzzStorage(db_file) as storage:
        mgr = OracleBaselineManager(
            storage=storage,
            engine=EngineKind.MOCK_BUGGY,
            model="test-model",
            teacher_forcing_mode=TeacherForcingMode.NATIVE_ECHO,
        )
        op = ScheduledOp(
            op_id="op1",
            kind=OpKind.TEACHER_FORCED_CHECK,
            prompt="hello world",
            delay_ms=10,
            cache_salt="salt1",
            check_against_oracle=True,
        )
        r1 = await mgr.get_or_capture(op, fake_executor)
        r2 = await mgr.get_or_capture(op, fake_executor)
        assert r1 == r2
        assert calls == 1


def test_grammar_validation_length_truncation_vs_malformed_json() -> None:
    """Truncated valid JSON prefixes with finish_reason='length' pass; malformed JSON fails."""
    thresholds = OracleThresholds()
    op = ScheduledOp(
        op_id="gram_0",
        kind=OpKind.GRAMMAR_MIX,
        prompt="Respond in JSON",
        max_tokens=64,
        json_schema=dict(DEFAULT_JSON_SCHEMA),
    )
    sched = Schedule(schedule_id="s_gram", seed=1, ops=[op])

    # 1. Truncated valid JSON prefix with finish_reason="length" -> no bug
    for prefix in (
        '{"answer": "hello',
        '{"answer": "hello", "valid": tr',
        '{"answer":',
        "{",
    ):
        res = OpExecutionResult(
            op_id="gram_0",
            kind=OpKind.GRAMMAR_MIX,
            success=True,
            text=prefix,
            finish_reason="length",
        )
        ev = evaluate_schedule_results(
            sched,
            [res],
            baselines={},
            thresholds=thresholds,
            teacher_forcing_mode=TeacherForcingMode.NATIVE_ECHO,
        )
        assert ev.bug_class is None, f"Unexpected bug for valid truncated prefix: {prefix!r}"

    # 2. Same truncated prefix with finish_reason="stop" -> GRAMMAR_VIOLATION
    res_stop = OpExecutionResult(
        op_id="gram_0",
        kind=OpKind.GRAMMAR_MIX,
        success=True,
        text='{"answer": "hello',
        finish_reason="stop",
    )
    ev_stop = evaluate_schedule_results(
        sched,
        [res_stop],
        baselines={},
        thresholds=thresholds,
        teacher_forcing_mode=TeacherForcingMode.NATIVE_ECHO,
    )
    assert ev_stop.bug_class == BugClass.GRAMMAR_VIOLATION

    # 3. Genuine malformed JSON even with finish_reason="length" -> GRAMMAR_VIOLATION
    for bad_text in (
        "not json at all",
        "{answer: 123",
        '{"answer": trux',
        '{"answer": "ok" "valid": true}',
        '{"answer": }',
    ):
        res_bad = OpExecutionResult(
            op_id="gram_0",
            kind=OpKind.GRAMMAR_MIX,
            success=True,
            text=bad_text,
            finish_reason="length",
        )
        ev_bad = evaluate_schedule_results(
            sched,
            [res_bad],
            baselines={},
            thresholds=thresholds,
            teacher_forcing_mode=TeacherForcingMode.NATIVE_ECHO,
        )
        assert ev_bad.bug_class == BugClass.GRAMMAR_VIOLATION, (
            f"Missed malformed JSON: {bad_text!r}"
        )

    # 4. HTTP 4xx is skipped and counted in http_4xx_skipped
    res_400 = OpExecutionResult(
        op_id="gram_0",
        kind=OpKind.GRAMMAR_MIX,
        success=False,
        http_status=400,
        error="HTTP 400: context exceeded",
    )
    ev_400 = evaluate_schedule_results(
        sched,
        [res_400],
        baselines={},
        thresholds=thresholds,
        teacher_forcing_mode=TeacherForcingMode.NATIVE_ECHO,
    )
    assert ev_400.bug_class is None
    assert ev_400.http_4xx_skipped == 1


async def test_oracle_baseline_mode_tagging_isolates_stock_vs_invariant(tmp_path: Path) -> None:
    """Stock vs invariant env/extra_args baselines must not collide in SQLite."""
    fp_stock = compute_engine_env_fingerprint(env={}, extra_args=[])
    fp_mlx_inv = compute_engine_env_fingerprint(env={"MLX_BATCH_INVARIANT": "1"}, extra_args=[])
    fp_vllm_inv = compute_engine_env_fingerprint(env={"VLLM_BATCH_INVARIANT": "1"}, extra_args=[])
    fp_extra = compute_engine_env_fingerprint(env={}, extra_args=["--enforce-eager"])

    assert len({fp_stock, fp_mlx_inv, fp_vllm_inv, fp_extra}) == 4

    db_file = tmp_path / "mode_tagged_baseline.db"
    op = ScheduledOp(
        op_id="op1",
        kind=OpKind.TEACHER_FORCED_CHECK,
        prompt="hello world",
        check_against_oracle=True,
    )

    async with KvfuzzStorage(db_file) as storage:
        calls: list[str] = []

        def _make_exec(tag: str):
            async def _exec(o: ScheduledOp) -> OpExecutionResult:
                calls.append(tag)
                return OpExecutionResult(op_id=o.op_id, kind=o.kind, success=True, text=tag)

            return _exec

        mgr_stock = OracleBaselineManager(
            storage=storage,
            engine=EngineKind.MLX_LM,
            model="test-model",
            teacher_forcing_mode=TeacherForcingMode.NATIVE_ECHO,
            engine_env_fingerprint=fp_stock,
        )
        mgr_mlx = OracleBaselineManager(
            storage=storage,
            engine=EngineKind.MLX_LM,
            model="test-model",
            teacher_forcing_mode=TeacherForcingMode.NATIVE_ECHO,
            engine_env_fingerprint=fp_mlx_inv,
        )
        mgr_extra = OracleBaselineManager(
            storage=storage,
            engine=EngineKind.MLX_LM,
            model="test-model",
            teacher_forcing_mode=TeacherForcingMode.NATIVE_ECHO,
            engine_env_fingerprint=fp_extra,
        )

        r_stock = await mgr_stock.get_or_capture(op, _make_exec("stock"))
        r_mlx = await mgr_mlx.get_or_capture(op, _make_exec("mlx_inv"))
        r_extra = await mgr_extra.get_or_capture(op, _make_exec("extra"))
        # Second call on stock hits cache
        r_stock_cached = await mgr_stock.get_or_capture(op, _make_exec("stock_again"))

        assert r_stock.text == "stock"
        assert r_mlx.text == "mlx_inv"
        assert r_extra.text == "extra"
        assert r_stock_cached.text == "stock"
        assert calls == ["stock", "mlx_inv", "extra"]

        # Direct storage lookup with mismatched fingerprint returns None
        stock_key = mgr_stock.make_cache_key(op)
        hit = await storage.get_oracle_baseline(stock_key, engine_env_fingerprint=fp_stock)
        miss = await storage.get_oracle_baseline(stock_key, engine_env_fingerprint=fp_mlx_inv)
        assert hit is not None
        assert miss is None
