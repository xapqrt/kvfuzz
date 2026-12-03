"""4-pass timing-aware concurrent schedule minimizer (ddmin + race classification)."""

from __future__ import annotations

import math
from typing import Any

import httpx

from kvfuzz.config import KvfuzzConfig
from kvfuzz.engines.base import EngineAdapter
from kvfuzz.fuzzer.loop import ScheduleEvaluation, ScheduleExecutor, evaluate_schedule_results
from kvfuzz.fuzzer.prompts import trim_prompt_suffix
from kvfuzz.oracle.baseline import OracleBaselineManager, compute_engine_env_fingerprint
from kvfuzz.schemas import (
    BugClass,
    BugReport,
    OpExecutionResult,
    Schedule,
    ScheduledOp,
    TeacherForcingMode,
    TimingClassification,
)
from kvfuzz.storage import KvfuzzStorage


def _rebuild_schedule(
    base_schedule: Schedule,
    ops: list[ScheduledOp],
    suffix: str,
) -> Schedule:
    """Create a derived Schedule with updated ops and lineage."""
    return Schedule(
        schedule_id=f"{base_schedule.schedule_id}_{suffix}",
        seed=base_schedule.seed,
        ops=ops,
        parent_id=base_schedule.schedule_id,
        mutation_lineage=[*base_schedule.mutation_lineage, suffix],
    )


class ScheduleMinimizer:
    """4-pass timing-aware concurrent schedule minimizer."""

    def __init__(
        self,
        config: KvfuzzConfig,
        oracle_adapter: EngineAdapter,
        stress_adapter: EngineAdapter,
        storage: KvfuzzStorage | None = None,
        executor: ScheduleExecutor | None = None,
    ) -> None:
        self.config = config
        self.oracle_adapter = oracle_adapter
        self.stress_adapter = stress_adapter
        self.storage = storage
        self.executor = executor or ScheduleExecutor(
            request_timeout_s=config.watchdog.request_timeout_s
        )
        self._stress_client: httpx.AsyncClient | None = None
        self._engine_env_fingerprint = compute_engine_env_fingerprint(
            env=config.engine.env,
            extra_args=config.engine.extra_args,
            command=config.engine.command,
        )

    def _matches_signature(
        self,
        ev: ScheduleEvaluation,
        target_bug_class: BugClass,
        orig_eval: ScheduleEvaluation | None,
    ) -> bool:
        """Verify that a subset evaluation preserves the original failure signature."""
        if ev.bug_class != target_bug_class:
            return False
        if orig_eval is None:
            return True
        if orig_eval.max_coarse_kl >= self.config.oracle.threshold_kl:
            if ev.max_coarse_kl < 0.5 * orig_eval.max_coarse_kl:
                return False
        elif ev.max_linf < 0.5 * orig_eval.max_linf:
            return False
        if orig_eval.first_divergent_pos is not None:
            if ev.first_divergent_pos is None:
                return False
            if abs(ev.first_divergent_pos - orig_eval.first_divergent_pos) > 2:
                return False
        return True

    async def _ensure_baselines(
        self,
        schedule: Schedule,
        teacher_forcing_mode: TeacherForcingMode,
        baselines: dict[str, OpExecutionResult] | None,
    ) -> dict[str, OpExecutionResult]:
        if baselines is not None:
            return baselines

        async with httpx.AsyncClient() as oracle_client:
            if self.storage is not None:
                mgr = OracleBaselineManager(
                    storage=self.storage,
                    engine=self.config.engine.kind,
                    model=self.config.engine.model,
                    teacher_forcing_mode=teacher_forcing_mode,
                    engine_env_fingerprint=self._engine_env_fingerprint,
                )

                async def _exec(op: ScheduledOp) -> OpExecutionResult:
                    return await self.oracle_adapter.execute_op(op, oracle_client)

                return await mgr.capture_schedule_baselines(schedule, _exec)

            captured: dict[str, OpExecutionResult] = {}
            for op in schedule.ops:
                if op.check_against_oracle:
                    captured[op.op_id] = await self.oracle_adapter.execute_op(op, oracle_client)
            return captured

    async def _run_trial(
        self,
        schedule: Schedule,
        baselines: dict[str, OpExecutionResult],
        teacher_forcing_mode: TeacherForcingMode,
        *,
        max_concurrency: int | None = None,
        use_hard_reset: bool = False,
        client: httpx.AsyncClient | None = None,
    ) -> ScheduleEvaluation:
        await self.stress_adapter.reset_kv_state(hard=use_hard_reset)

        concurrency = (
            max_concurrency if max_concurrency is not None else self.config.fuzz.max_concurrency
        )
        if use_hard_reset and client is None:
            async with httpx.AsyncClient() as fresh_client:
                results = await self.executor.execute_schedule(
                    self.stress_adapter,
                    schedule,
                    max_concurrency=concurrency,
                    client=fresh_client,
                )
        else:
            results = await self.executor.execute_schedule(
                self.stress_adapter,
                schedule,
                max_concurrency=concurrency,
                client=client or self._stress_client,
            )
        metrics = await self.stress_adapter.scrape_metrics()
        return evaluate_schedule_results(
            schedule=schedule,
            results=results,
            baselines=baselines,
            thresholds=self.config.oracle,
            teacher_forcing_mode=teacher_forcing_mode,
            metrics=metrics,
        )

    async def _run_serialized_trial(
        self,
        schedule: Schedule,
        baselines: dict[str, OpExecutionResult],
        teacher_forcing_mode: TeacherForcingMode,
        *,
        use_hard_reset: bool = False,
    ) -> ScheduleEvaluation:
        """Execute every op strictly one-by-one in schedule order with zero overlap."""
        await self.stress_adapter.reset_kv_state(hard=use_hard_reset)
        collected: list[OpExecutionResult] = []
        async with httpx.AsyncClient() as client:
            for op in schedule.ops:
                single_op = op.model_copy(update={"delay_ms": 0})
                single_sched = Schedule(
                    schedule_id=f"{schedule.schedule_id}_seq_{op.op_id}",
                    seed=schedule.seed,
                    ops=[single_op],
                )
                res_list = await self.executor.execute_schedule(
                    self.stress_adapter,
                    single_sched,
                    max_concurrency=1,
                    client=client,
                )
                collected.extend(res_list)

        metrics = await self.stress_adapter.scrape_metrics()
        return evaluate_schedule_results(
            schedule=schedule,
            results=collected,
            baselines=baselines,
            thresholds=self.config.oracle,
            teacher_forcing_mode=teacher_forcing_mode,
            metrics=metrics,
        )

    async def _reproduces(
        self,
        schedule: Schedule,
        target_bug_class: BugClass,
        baselines: dict[str, OpExecutionResult],
        teacher_forcing_mode: TeacherForcingMode,
        *,
        trials: int = 1,
        required_hits: int = 1,
        use_hard_reset: bool = False,
        orig_eval: ScheduleEvaluation | None = None,
    ) -> tuple[bool, ScheduleEvaluation | None]:
        hits = 0
        last_matching: ScheduleEvaluation | None = None
        for _ in range(trials):
            ev = await self._run_trial(
                schedule,
                baselines,
                teacher_forcing_mode,
                use_hard_reset=use_hard_reset,
            )
            if self._matches_signature(ev, target_bug_class, orig_eval):
                hits += 1
                last_matching = ev
                if hits >= required_hits:
                    return True, last_matching
        return False, last_matching

    async def _pass1_confirm(
        self,
        schedule: Schedule,
        target_bug_class: BugClass,
        baselines: dict[str, OpExecutionResult],
        teacher_forcing_mode: TeacherForcingMode,
        *,
        trials: int,
        use_hard_reset: bool,
    ) -> tuple[int, ScheduleEvaluation | None]:
        hits = 0
        last_matching: ScheduleEvaluation | None = None
        for _ in range(trials):
            ev = await self._run_trial(
                schedule,
                baselines,
                teacher_forcing_mode,
                use_hard_reset=use_hard_reset,
            )
            if ev.bug_class == target_bug_class:
                hits += 1
                last_matching = ev
        return hits, last_matching

    async def _pass2_ddmin_ops(
        self,
        schedule: Schedule,
        target_bug_class: BugClass,
        victim_op_id: str,
        baselines: dict[str, OpExecutionResult],
        teacher_forcing_mode: TeacherForcingMode,
        *,
        probe_trials: int,
        use_hard_reset: bool = False,
        orig_eval: ScheduleEvaluation | None = None,
    ) -> tuple[list[ScheduledOp], ScheduleEvaluation | None]:
        """Zeller's ddmin over schedule.ops while locking victim_op_id."""
        victim_ops = [op for op in schedule.ops if op.op_id == victim_op_id]
        if not victim_ops:
            return list(schedule.ops), None

        others = [op for op in schedule.ops if op.op_id != victim_op_id]
        best_eval: ScheduleEvaluation | None = None
        step_counter = 0

        def _ordered_subset(candidate_others: list[ScheduledOp]) -> list[ScheduledOp]:
            keep = {victim_op_id, *(op.op_id for op in candidate_others)}
            return [op for op in schedule.ops if op.op_id in keep]

        # Fast-path: check if victim op alone reproduces the bug
        step_counter += 1
        solo_sched = _rebuild_schedule(schedule, _ordered_subset([]), f"ddmin_{step_counter}")
        repro, ev = await self._reproduces(
            solo_sched,
            target_bug_class,
            baselines,
            teacher_forcing_mode,
            trials=probe_trials,
            use_hard_reset=use_hard_reset,
            orig_eval=orig_eval,
        )
        if repro:
            return _ordered_subset([]), ev

        if not others:
            return _ordered_subset(others), best_eval

        n = 2
        while len(others) >= 2:
            chunk_size = math.ceil(len(others) / n)
            chunks = [others[i : i + chunk_size] for i in range(0, len(others), chunk_size)]
            reduced = False

            # Try each chunk alone (skip if only 1 chunk, as chunk == others)
            if len(chunks) > 1:
                for chunk in chunks:
                    step_counter += 1
                    cand_ops = _ordered_subset(chunk)
                    cand_sched = _rebuild_schedule(schedule, cand_ops, f"ddmin_{step_counter}")
                    repro, ev = await self._reproduces(
                        cand_sched,
                        target_bug_class,
                        baselines,
                        teacher_forcing_mode,
                        trials=probe_trials,
                        use_hard_reset=use_hard_reset,
                        orig_eval=orig_eval,
                    )
                    if repro:
                        others = chunk
                        n = 2
                        best_eval = ev
                        reduced = True
                        break

            if reduced:
                if not others:
                    break
                continue

            # Try each complement (others \ chunk)
            if len(chunks) > 1:
                for idx in range(len(chunks)):
                    complement = [op for j, ch in enumerate(chunks) if j != idx for op in ch]
                    step_counter += 1
                    cand_ops = _ordered_subset(complement)
                    cand_sched = _rebuild_schedule(schedule, cand_ops, f"ddmin_{step_counter}")
                    repro, ev = await self._reproduces(
                        cand_sched,
                        target_bug_class,
                        baselines,
                        teacher_forcing_mode,
                        trials=probe_trials,
                        use_hard_reset=use_hard_reset,
                        orig_eval=orig_eval,
                    )
                    if repro:
                        others = complement
                        n = max(n - 1, 2)
                        best_eval = ev
                        reduced = True
                        break

            if reduced:
                if not others:
                    break
                continue

            if n >= len(others):
                break
            n = min(len(others), n * 2)

        return _ordered_subset(others), best_eval

    async def _pass3_timing_relaxation(
        self,
        schedule: Schedule,
        ops: list[ScheduledOp],
        target_bug_class: BugClass,
        baselines: dict[str, OpExecutionResult],
        teacher_forcing_mode: TeacherForcingMode,
        *,
        probe_trials: int,
        use_hard_reset: bool = False,
        orig_eval: ScheduleEvaluation | None = None,
    ) -> tuple[TimingClassification, list[ScheduledOp], ScheduleEvaluation | None]:
        """Classify STATELESS_SINGLE_OP, SEQUENTIAL_STATE_BUG, or CONCURRENT_RACE."""
        if len(ops) == 1:
            zero_ops = [ops[0].model_copy(update={"delay_ms": 0})]
            zero_sched = _rebuild_schedule(schedule, zero_ops, "pass3_single")
            repro, single_eval = await self._reproduces(
                zero_sched,
                target_bug_class,
                baselines,
                teacher_forcing_mode,
                trials=probe_trials,
                use_hard_reset=use_hard_reset,
                orig_eval=orig_eval,
            )
            if repro:
                return TimingClassification.STATELESS_SINGLE_OP, zero_ops, single_eval
            cur_sched = _rebuild_schedule(schedule, ops, "pass3_single_orig")
            _, orig_single_eval = await self._reproduces(
                cur_sched,
                target_bug_class,
                baselines,
                teacher_forcing_mode,
                trials=probe_trials,
                use_hard_reset=use_hard_reset,
                orig_eval=orig_eval,
            )
            return TimingClassification.STATELESS_SINGLE_OP, ops, orig_single_eval

        cur_sched = _rebuild_schedule(schedule, ops, "pass3_seq")
        seq_eval = await self._run_serialized_trial(
            cur_sched,
            baselines,
            teacher_forcing_mode,
            use_hard_reset=use_hard_reset,
        )
        if self._matches_signature(seq_eval, target_bug_class, orig_eval):
            # Sequential bug: delays are not needed for overlap; zero them out if safe.
            zero_ops = [op.model_copy(update={"delay_ms": 0}) for op in ops]
            zero_sched = _rebuild_schedule(schedule, zero_ops, "pass3_seq_zero")
            zero_seq_eval = await self._run_serialized_trial(
                zero_sched,
                baselines,
                teacher_forcing_mode,
                use_hard_reset=use_hard_reset,
            )
            if self._matches_signature(zero_seq_eval, target_bug_class, orig_eval):
                return TimingClassification.SEQUENTIAL_STATE_BUG, zero_ops, zero_seq_eval
            return TimingClassification.SEQUENTIAL_STATE_BUG, ops, seq_eval

        # Disappeared when serialized -> CONCURRENT_RACE.
        # First try simultaneous barrier launch (all delay_ms = 0).
        zero_ops = [op.model_copy(update={"delay_ms": 0}) for op in ops]
        zero_sched = _rebuild_schedule(schedule, zero_ops, "pass3_barrier0")
        repro, barrier_eval = await self._reproduces(
            zero_sched,
            target_bug_class,
            baselines,
            teacher_forcing_mode,
            trials=probe_trials,
            use_hard_reset=use_hard_reset,
            orig_eval=orig_eval,
        )
        if repro:
            return TimingClassification.CONCURRENT_RACE, zero_ops, barrier_eval

        # Otherwise binary-search each non-zero delay_ms toward 0ms.
        relaxed = list(ops)
        best_eval: ScheduleEvaluation | None = None
        for idx, op in enumerate(relaxed):
            if op.delay_ms <= 0:
                continue
            lo = 0
            hi = op.delay_ms
            best_delay = hi
            while lo <= hi:
                mid = (lo + hi) // 2
                trial_ops = [
                    cur.model_copy(update={"delay_ms": mid}) if j == idx else cur
                    for j, cur in enumerate(relaxed)
                ]
                trial_sched = _rebuild_schedule(schedule, trial_ops, f"pass3_d{idx}_{mid}")
                ok, ev = await self._reproduces(
                    trial_sched,
                    target_bug_class,
                    baselines,
                    teacher_forcing_mode,
                    trials=probe_trials,
                    use_hard_reset=use_hard_reset,
                    orig_eval=orig_eval,
                )
                if ok:
                    best_delay = mid
                    best_eval = ev
                    hi = mid - 1
                else:
                    lo = mid + 1
            relaxed[idx] = op.model_copy(update={"delay_ms": best_delay})

        return TimingClassification.CONCURRENT_RACE, relaxed, best_eval

    async def _pass4_trim_prompts(
        self,
        schedule: Schedule,
        ops: list[ScheduledOp],
        target_bug_class: BugClass,
        baselines: dict[str, OpExecutionResult],
        teacher_forcing_mode: TeacherForcingMode,
        *,
        probe_trials: int,
        use_hard_reset: bool = False,
        orig_eval: ScheduleEvaluation | None = None,
    ) -> tuple[list[ScheduledOp], ScheduleEvaluation | None]:
        """Halve / binary-search prompt tokens while preserving BugClass."""
        trimmed_ops = list(ops)
        best_eval: ScheduleEvaluation | None = None

        async with httpx.AsyncClient() as oracle_client:
            for idx, op in enumerate(trimmed_ops):
                tokens = op.prompt.split()
                if len(tokens) <= 1:
                    continue

                lo = 1
                hi = len(tokens)
                best_count = hi

                while lo <= hi:
                    mid = (lo + hi) // 2
                    if mid == best_count:
                        break
                    new_prompt = trim_prompt_suffix(op.prompt, mid)
                    cand_op = op.model_copy(update={"prompt": new_prompt})
                    cand_ops = [cand_op if j == idx else cur for j, cur in enumerate(trimmed_ops)]
                    cand_sched = _rebuild_schedule(schedule, cand_ops, f"pass4_p{idx}_{mid}")

                    # Capture fresh oracle baseline for the trimmed prompt if needed
                    trial_baselines = dict(baselines)
                    if cand_op.check_against_oracle:
                        trial_baselines[cand_op.op_id] = await self.oracle_adapter.execute_op(
                            cand_op, oracle_client
                        )

                    ok, ev = await self._reproduces(
                        cand_sched,
                        target_bug_class,
                        trial_baselines,
                        teacher_forcing_mode,
                        trials=probe_trials,
                        use_hard_reset=use_hard_reset,
                        orig_eval=orig_eval,
                    )
                    if ok:
                        best_count = mid
                        best_eval = ev
                        baselines = trial_baselines
                        hi = mid - 1
                    else:
                        lo = mid + 1

                if best_count < len(tokens):
                    trimmed_ops[idx] = op.model_copy(
                        update={"prompt": trim_prompt_suffix(op.prompt, best_count)}
                    )

        return trimmed_ops, best_eval

    async def _pass5_cold_verify(
        self,
        minimized_schedule: Schedule,
        target_bug_class: BugClass,
        timing_class: TimingClassification,
        baselines: dict[str, OpExecutionResult],
        teacher_forcing_mode: TeacherForcingMode,
        *,
        trials: int = 3,
        orig_eval: ScheduleEvaluation | None = None,
    ) -> tuple[int, int, float, ScheduleEvaluation | None]:
        """Pass 5: Mandatory cold-start verification gate (3 replays with hard=True)."""
        hits = 0
        last_matching: ScheduleEvaluation | None = None
        last_eval: ScheduleEvaluation | None = None
        for _ in range(trials):
            if timing_class == TimingClassification.SEQUENTIAL_STATE_BUG:
                ev = await self._run_serialized_trial(
                    minimized_schedule,
                    baselines,
                    teacher_forcing_mode,
                    use_hard_reset=True,
                )
            else:
                ev = await self._run_trial(
                    minimized_schedule,
                    baselines,
                    teacher_forcing_mode,
                    use_hard_reset=True,
                )
            last_eval = ev
            if self._matches_signature(ev, target_bug_class, orig_eval):
                hits += 1
                last_matching = ev
        cold_repro_rate = hits / float(trials)
        return hits, trials, cold_repro_rate, last_matching or last_eval

    async def minimize(
        self,
        schedule: Schedule,
        bug_class: BugClass,
        victim_op_id: str,
        baselines: dict[str, OpExecutionResult] | None = None,
        *,
        bug_id: str | None = None,
        hard_restart: bool = False,
    ) -> BugReport | None:
        """Run all 4 minimization passes and return a BugReport (or None if 0/R)."""
        async with httpx.AsyncClient() as stress_client:
            self._stress_client = stress_client
            try:
                return await self._minimize_impl(
                    schedule,
                    bug_class,
                    victim_op_id,
                    baselines,
                    bug_id=bug_id,
                    hard_restart=hard_restart,
                )
            finally:
                self._stress_client = None

    async def _minimize_impl(
        self,
        schedule: Schedule,
        bug_class: BugClass,
        victim_op_id: str,
        baselines: dict[str, OpExecutionResult] | None = None,
        *,
        bug_id: str | None = None,
        hard_restart: bool = False,
    ) -> BugReport | None:
        caps = await self.stress_adapter.probe_capabilities()
        tf_mode = caps.teacher_forcing_mode
        resolved_baselines = await self._ensure_baselines(schedule, tf_mode, baselines)

        use_hard_reset = hard_restart
        trials = max(1, self.config.fuzz.repro_trials)
        hits, pass1_eval = await self._pass1_confirm(
            schedule,
            bug_class,
            resolved_baselines,
            tf_mode,
            trials=trials,
            use_hard_reset=use_hard_reset,
        )
        repro_rate = hits / float(trials)
        resolved_bug_id = bug_id or f"bug_{schedule.schedule_id}_{bug_class.value}"

        if hits == 0:
            return None

        if hits == 1 and trials >= 3:
            ev = pass1_eval
            return BugReport(
                bug_id=resolved_bug_id,
                engine=self.config.engine.kind,
                engine_version=self.stress_adapter.engine_version,
                engine_env_fingerprint=self._engine_env_fingerprint,
                teacher_forcing_mode=tf_mode,
                bug_class=bug_class,
                timing_class=TimingClassification.FLAKY,
                victim_op_id=victim_op_id,
                first_divergent_pos=ev.first_divergent_pos if ev else None,
                max_coarse_kl_lower_bound=ev.max_coarse_kl if ev else 0.0,
                max_linf_error=ev.max_linf if ev else 0.0,
                margin_at_flip=ev.margin_at_flip if ev else None,
                repro_rate=repro_rate,
                original_op_count=len(schedule.ops),
                minimized_op_count=len(schedule.ops),
                schedule=schedule,
                minimized_schedule=schedule,
                diagnostics={"pass1_hits": hits, "pass1_trials": trials, "flaky": True},
            )

        probe_trials = 1 if hits == trials else max(1, self.config.fuzz.minimize_repro_trials)

        async def _run_passes_2_to_5(
            hard: bool,
        ) -> tuple[
            list[ScheduledOp],
            TimingClassification,
            list[ScheduledOp],
            Schedule,
            dict[str, OpExecutionResult],
            int,
            int,
            float,
            ScheduleEvaluation | None,
        ]:
            min_ops_cur, pass2_ev = await self._pass2_ddmin_ops(
                schedule,
                bug_class,
                victim_op_id,
                resolved_baselines,
                tf_mode,
                probe_trials=probe_trials,
                use_hard_reset=hard,
                orig_eval=pass1_eval,
            )
            t_class, relaxed_ops_cur, pass3_ev = await self._pass3_timing_relaxation(
                schedule,
                min_ops_cur,
                bug_class,
                resolved_baselines,
                tf_mode,
                probe_trials=probe_trials,
                use_hard_reset=hard,
                orig_eval=pass1_eval,
            )
            trimmed_ops_cur, pass4_ev = await self._pass4_trim_prompts(
                schedule,
                relaxed_ops_cur,
                bug_class,
                resolved_baselines,
                tf_mode,
                probe_trials=probe_trials,
                use_hard_reset=hard,
                orig_eval=pass1_eval,
            )
            min_sched = _rebuild_schedule(schedule, trimmed_ops_cur, "minimized")
            fin_baselines = await self._ensure_baselines(min_sched, tf_mode, None)
            c_hits, c_trials, c_rate, p5_ev = await self._pass5_cold_verify(
                min_sched,
                bug_class,
                t_class,
                fin_baselines,
                tf_mode,
                trials=3,
                orig_eval=pass1_eval,
            )
            chosen = (
                p5_ev
                if (p5_ev is not None and p5_ev.bug_class == bug_class)
                else (pass4_ev or pass3_ev or pass2_ev or pass1_eval)
            )
            return (
                min_ops_cur,
                t_class,
                trimmed_ops_cur,
                min_sched,
                fin_baselines,
                c_hits,
                c_trials,
                c_rate,
                chosen,
            )

        escalated_to_hard_reset = False
        (
            min_ops,
            timing_class,
            trimmed_ops,
            minimized_schedule,
            final_baselines,
            cold_hits,
            cold_trials,
            cold_repro_rate,
            chosen_eval,
        ) = await _run_passes_2_to_5(use_hard_reset)

        if cold_repro_rate < (2.0 / 3.0) and not use_hard_reset:
            use_hard_reset = True
            escalated_to_hard_reset = True
            (
                min_ops,
                timing_class,
                trimmed_ops,
                minimized_schedule,
                final_baselines,
                cold_hits,
                cold_trials,
                cold_repro_rate,
                chosen_eval,
            ) = await _run_passes_2_to_5(True)

        serialized_baselines = {
            op_id: [step.model_dump() for step in res.steps]
            for op_id, res in final_baselines.items()
        }
        diagnostics: dict[str, Any] = {
            "pass1_hits": hits,
            "pass1_trials": trials,
            "pass1_repro_rate": repro_rate,
            "pass2_op_count": len(min_ops),
            "pass3_timing_class": timing_class.value,
            "pass4_op_count": len(trimmed_ops),
            "cold_hits": cold_hits,
            "cold_trials": cold_trials,
            "cold_repro_rate": cold_repro_rate,
            "used_hard_reset": use_hard_reset,
            "escalated_to_hard_reset": escalated_to_hard_reset,
            "oracle_baselines": serialized_baselines,
        }
        if chosen_eval is not None and chosen_eval.diagnostics:
            diagnostics["eval"] = chosen_eval.diagnostics

        report = BugReport(
            bug_id=resolved_bug_id,
            engine=self.config.engine.kind,
            engine_version=self.stress_adapter.engine_version,
            engine_env_fingerprint=self._engine_env_fingerprint,
            teacher_forcing_mode=tf_mode,
            bug_class=bug_class,
            timing_class=timing_class,
            victim_op_id=victim_op_id,
            first_divergent_pos=chosen_eval.first_divergent_pos if chosen_eval else None,
            max_coarse_kl_lower_bound=chosen_eval.max_coarse_kl if chosen_eval else 0.0,
            max_linf_error=chosen_eval.max_linf if chosen_eval else 0.0,
            margin_at_flip=chosen_eval.margin_at_flip if chosen_eval else None,
            repro_rate=cold_repro_rate,
            original_op_count=len(schedule.ops),
            minimized_op_count=len(minimized_schedule.ops),
            schedule=schedule,
            minimized_schedule=minimized_schedule,
            diagnostics=diagnostics,
        )

        if self.storage is not None:
            await self.storage.save_bug_report(report)

        return report
