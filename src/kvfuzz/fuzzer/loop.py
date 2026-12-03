"""Concurrent schedule execution and coverage-guided fuzzing loop."""

from __future__ import annotations

import asyncio
import contextlib
import json
import random
import time
from collections.abc import Awaitable, Callable
from typing import Any
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, ConfigDict, Field

from kvfuzz.config import KvfuzzConfig, OracleThresholds
from kvfuzz.engines.base import EngineAdapter
from kvfuzz.fuzzer.coverage import CoverageCorpus, TransitionKey, extract_transition_key
from kvfuzz.fuzzer.mutators import build_seed_schedule, mutate_schedule
from kvfuzz.oracle.baseline import OracleBaselineManager, compute_engine_env_fingerprint
from kvfuzz.oracle.canary import detect_canary_leak
from kvfuzz.oracle.differential import compare_steps
from kvfuzz.schemas import (
    BugClass,
    OpExecutionResult,
    OpKind,
    Schedule,
    ScheduledOp,
    TeacherForcingMode,
)
from kvfuzz.storage import KvfuzzStorage


class ScheduleEvaluation(BaseModel):
    """Aggregated execution, coverage, and oracle-differential outcome for a schedule."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schedule: Schedule
    results: list[OpExecutionResult]
    transition_key: TransitionKey
    max_coarse_kl: float = 0.0
    max_linf: float = 0.0
    http_4xx_skipped: int = 0
    bug_class: BugClass | None = None
    victim_op_id: str | None = None
    first_divergent_pos: int | None = None
    margin_at_flip: float | None = None
    diagnostics: dict[str, Any] = Field(default_factory=dict)


class ScheduleExecutor:
    """Executes a Schedule concurrently with barrier-sync for delay_ms==0 ops."""

    def __init__(self, raw_tcp_abort: bool = False, request_timeout_s: float = 30.0) -> None:
        self.raw_tcp_abort = raw_tcp_abort
        self.request_timeout_s = request_timeout_s

    async def execute_raw_sse_abort(self, base_url: str, op: ScheduledOp) -> OpExecutionResult:
        """Open a raw TCP socket, send an SSE POST, and drop the socket mid-stream."""
        parsed = urlparse(base_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        path = f"{parsed.path.rstrip('/')}/v1/completions"
        payload = json.dumps(
            {
                "prompt": op.prompt,
                "max_tokens": op.max_tokens,
                "temperature": op.temperature,
                "seed": op.seed,
                "stream": True,
                "echo": op.echo,
                "logprobs": op.top_logprobs,
            }
        ).encode("utf-8")
        request_bytes = (
            f"POST {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            "Content-Type: application/json\r\n"
            "Accept: text/event-stream\r\n"
            f"Content-Length: {len(payload)}\r\n"
            "Connection: close\r\n\r\n"
        ).encode("ascii") + payload

        start_ts = time.perf_counter()
        chunks_seen = 0
        cancel_after = op.cancel_after_chunks or 1
        writer: asyncio.StreamWriter | None = None
        try:
            reader, stream_writer = await asyncio.wait_for(
                asyncio.open_connection(host, port),
                timeout=self.request_timeout_s,
            )
            writer = stream_writer
            stream_writer.write(request_bytes)
            await stream_writer.drain()

            while chunks_seen < cancel_after:
                line = await asyncio.wait_for(
                    reader.readline(),
                    timeout=self.request_timeout_s,
                )
                if not line:
                    break
                if line.startswith(b"data:"):
                    chunks_seen += 1
                    if chunks_seen >= cancel_after:
                        break
            stream_writer.transport.abort()
            return OpExecutionResult(
                op_id=op.op_id,
                kind=op.kind,
                success=True,
                http_status=200,
                cancelled=True,
                latency_ms=(time.perf_counter() - start_ts) * 1000.0,
            )
        except Exception as exc:  # noqa: BLE001
            if writer is not None:
                writer.transport.abort()
            return OpExecutionResult(
                op_id=op.op_id,
                kind=op.kind,
                success=False,
                error=f"Raw SSE abort error: {exc}",
                cancelled=chunks_seen > 0,
                latency_ms=(time.perf_counter() - start_ts) * 1000.0,
            )

    async def execute_schedule(
        self,
        adapter: EngineAdapter,
        schedule: Schedule,
        *,
        max_concurrency: int = 4,
        client: httpx.AsyncClient | None = None,
    ) -> list[OpExecutionResult]:
        """Execute all ops in ``schedule`` respecting delay_ms and concurrency limits."""
        if not schedule.ops:
            return []

        semaphore = asyncio.Semaphore(max(1, max_concurrency))
        zero_delay_indices = [i for i, op in enumerate(schedule.ops) if op.delay_ms == 0]
        barrier_count = min(len(zero_delay_indices), max(1, max_concurrency))
        barrier = asyncio.Barrier(barrier_count) if barrier_count >= 2 else None
        barrier_indices = set(zero_delay_indices[:barrier_count])

        active_count = 0
        peak_active = 0
        results: list[OpExecutionResult | None] = [None] * len(schedule.ops)

        async def _run_one(idx: int, op: ScheduledOp, http_client: httpx.AsyncClient) -> None:
            nonlocal active_count, peak_active
            if op.delay_ms > 0:
                await asyncio.sleep(op.delay_ms / 1000.0)

            async with semaphore:
                if barrier is not None and idx in barrier_indices:
                    with contextlib.suppress(asyncio.BrokenBarrierError, TimeoutError):
                        await asyncio.wait_for(barrier.wait(), timeout=5.0)

                active_count += 1
                if active_count > peak_active:
                    peak_active = active_count
                entered_concurrent = active_count > 1
                try:
                    if (
                        self.raw_tcp_abort
                        and (op.kind == OpKind.STREAM_CANCEL or op.cancel_after_chunks is not None)
                    ):
                        res = await self.execute_raw_sse_abort(adapter.base_url, op)
                    else:
                        res = await adapter.execute_op(op, http_client)
                finally:
                    exited_concurrent = active_count > 1 or peak_active > 1
                    active_count -= 1

                if entered_concurrent or exited_concurrent:
                    res = res.model_copy(update={"was_concurrent": True})
                results[idx] = res

        if client is not None:
            await asyncio.gather(
                *(_run_one(i, op, client) for i, op in enumerate(schedule.ops))
            )
        else:
            async with httpx.AsyncClient() as owned_client:
                await asyncio.gather(
                    *(_run_one(i, op, owned_client) for i, op in enumerate(schedule.ops))
                )

        return [r for r in results if r is not None]


class _TruncatedEOF(Exception):
    """Raised when a partial JSON prefix ends cleanly at EOF."""


class _JsonPrefixSyntaxError(Exception):
    """Raised when a JSON prefix contains a syntax error before EOF."""


class _JsonPrefixParser:
    """Incremental-style JSON syntax validator for truncated finish_reason='length' outputs."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.pos = 0
        self.n = len(text)

    def _skip_ws(self) -> None:
        while self.pos < self.n and self.text[self.pos] in " \t\r\n":
            self.pos += 1

    def parse_prefix(self) -> bool:
        try:
            self._parse_value()
            self._skip_ws()
            return self.pos == self.n
        except _TruncatedEOF:
            return True
        except _JsonPrefixSyntaxError:
            return False

    def _parse_value(self) -> None:
        self._skip_ws()
        if self.pos >= self.n:
            raise _TruncatedEOF
        ch = self.text[self.pos]
        if ch == "{":
            self._parse_object()
        elif ch == "[":
            self._parse_array()
        elif ch == '"':
            self._parse_string()
        elif ch in "-0123456789":
            self._parse_number()
        elif ch == "t":
            self._parse_literal("true")
        elif ch == "f":
            self._parse_literal("false")
        elif ch == "n":
            self._parse_literal("null")
        else:
            raise _JsonPrefixSyntaxError

    def _parse_literal(self, lit: str) -> None:
        for expected in lit:
            if self.pos >= self.n:
                raise _TruncatedEOF
            if self.text[self.pos] != expected:
                raise _JsonPrefixSyntaxError
            self.pos += 1

    def _parse_string(self) -> None:
        self.pos += 1  # consume opening '"'
        while True:
            if self.pos >= self.n:
                raise _TruncatedEOF
            ch = self.text[self.pos]
            self.pos += 1
            if ch == '"':
                return
            if ord(ch) < 0x20:
                raise _JsonPrefixSyntaxError
            if ch == "\\":
                if self.pos >= self.n:
                    raise _TruncatedEOF
                esc = self.text[self.pos]
                self.pos += 1
                if esc in '"\\/bfnrt':
                    continue
                if esc == "u":
                    for _ in range(4):
                        if self.pos >= self.n:
                            raise _TruncatedEOF
                        if self.text[self.pos] not in "0123456789abcdefABCDEF":
                            raise _JsonPrefixSyntaxError
                        self.pos += 1
                else:
                    raise _JsonPrefixSyntaxError

    def _parse_number(self) -> None:
        if self.text[self.pos] == "-":
            self.pos += 1
            if self.pos >= self.n:
                raise _TruncatedEOF
        if self.text[self.pos] == "0":
            self.pos += 1
            if self.pos < self.n and self.text[self.pos].isdigit():
                raise _JsonPrefixSyntaxError
        elif self.text[self.pos] in "123456789":
            while self.pos < self.n and self.text[self.pos].isdigit():
                self.pos += 1
        else:
            raise _JsonPrefixSyntaxError

        if self.pos < self.n and self.text[self.pos] == ".":
            self.pos += 1
            if self.pos >= self.n:
                raise _TruncatedEOF
            if not self.text[self.pos].isdigit():
                raise _JsonPrefixSyntaxError
            while self.pos < self.n and self.text[self.pos].isdigit():
                self.pos += 1

        if self.pos < self.n and self.text[self.pos] in "eE":
            self.pos += 1
            if self.pos >= self.n:
                raise _TruncatedEOF
            if self.text[self.pos] in "+-":
                self.pos += 1
                if self.pos >= self.n:
                    raise _TruncatedEOF
            if not self.text[self.pos].isdigit():
                raise _JsonPrefixSyntaxError
            while self.pos < self.n and self.text[self.pos].isdigit():
                self.pos += 1

    def _parse_object(self) -> None:
        self.pos += 1  # consume '{'
        self._skip_ws()
        if self.pos >= self.n:
            raise _TruncatedEOF
        if self.text[self.pos] == "}":
            self.pos += 1
            return
        while True:
            self._skip_ws()
            if self.pos >= self.n:
                raise _TruncatedEOF
            if self.text[self.pos] != '"':
                raise _JsonPrefixSyntaxError
            self._parse_string()
            self._skip_ws()
            if self.pos >= self.n:
                raise _TruncatedEOF
            if self.text[self.pos] != ":":
                raise _JsonPrefixSyntaxError
            self.pos += 1
            self._parse_value()
            self._skip_ws()
            if self.pos >= self.n:
                raise _TruncatedEOF
            if self.text[self.pos] == "}":
                self.pos += 1
                return
            if self.text[self.pos] != ",":
                raise _JsonPrefixSyntaxError
            self.pos += 1

    def _parse_array(self) -> None:
        self.pos += 1  # consume '['
        self._skip_ws()
        if self.pos >= self.n:
            raise _TruncatedEOF
        if self.text[self.pos] == "]":
            self.pos += 1
            return
        while True:
            self._parse_value()
            self._skip_ws()
            if self.pos >= self.n:
                raise _TruncatedEOF
            if self.text[self.pos] == "]":
                self.pos += 1
                return
            if self.text[self.pos] != ",":
                raise _JsonPrefixSyntaxError
            self.pos += 1


def _is_valid_json_prefix(text: str, json_schema: dict[str, Any]) -> bool:
    """Return True if ``text`` is a valid truncated JSON prefix for ``json_schema``."""
    stripped = text.strip()
    if not stripped:
        return False
    if json_schema.get("type") == "object" and not stripped.startswith("{"):
        return False
    return _JsonPrefixParser(stripped).parse_prefix()


def _check_grammar_compliance(
    text: str,
    json_schema: dict[str, Any],
    finish_reason: str | None = None,
) -> bool:
    """Validate that generated text is valid JSON matching schema, or valid prefix if truncated."""
    stripped = text.strip()
    if not stripped:
        return False
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        if finish_reason == "length":
            return _is_valid_json_prefix(stripped, json_schema)
        return False
    required = json_schema.get("required")
    if isinstance(required, list):
        if not isinstance(parsed, dict):
            return False
        if not all(key in parsed for key in required):
            return False
    if json_schema.get("additionalProperties") is False and isinstance(parsed, dict):
        props = json_schema.get("properties")
        if isinstance(props, dict) and any(k not in props for k in parsed):
            return False
    return True


def evaluate_schedule_results(
    schedule: Schedule,
    results: list[OpExecutionResult],
    baselines: dict[str, OpExecutionResult],
    thresholds: OracleThresholds,
    teacher_forcing_mode: TeacherForcingMode,
    metrics: dict[str, Any] | None = None,
) -> ScheduleEvaluation:
    """Evaluate execution results against oracle baselines, canary, and grammar rules."""
    transition_key = extract_transition_key(schedule, results, metrics=metrics)
    results_by_id = {r.op_id: r for r in results}

    detected_bug: BugClass | None = None
    victim_op_id: str | None = None
    first_divergent_pos: int | None = None
    margin_at_flip: float | None = None
    max_kl = 0.0
    max_linf = 0.0
    http_4xx_skipped = 0
    diagnostics: dict[str, Any] = {}

    for op in schedule.ops:
        res = results_by_id.get(op.op_id)
        if res is None:
            continue

        if not res.success and op.kind != OpKind.STREAM_CANCEL:
            if res.http_status is not None and 400 <= res.http_status < 500:
                http_4xx_skipped += 1
                continue
            err_lower = (res.error or "").lower()
            if res.http_status is not None and res.http_status >= 500:
                detected_bug = BugClass.HTTP_5XX_ERROR
            elif "timeout" in err_lower or "hang" in err_lower:
                detected_bug = BugClass.SERVER_HANG
            else:
                detected_bug = BugClass.SERVER_CRASH
            victim_op_id = op.op_id
            diagnostics["error"] = res.error
            break

        if (
            op.json_schema is not None
            and res.success
            and not _check_grammar_compliance(
                res.text,
                op.json_schema,
                finish_reason=res.finish_reason,
            )
        ):
            detected_bug = BugClass.GRAMMAR_VIOLATION
            victim_op_id = op.op_id
            diagnostics["invalid_json_text"] = res.text[:200]
            break

        if op.kind == OpKind.CANARY_PROBE and op.canary_token and res.success:
            leak = detect_canary_leak(
                canary_token=op.canary_token,
                probe_result=res,
                baseline_result=baselines.get(op.op_id),
                threshold_delta=thresholds.canary_logprob_delta,
            )
            if leak.leaked:
                detected_bug = BugClass.CROSS_REQUEST_CANARY_LEAK
                victim_op_id = op.op_id
                diagnostics["canary_leak"] = leak.model_dump()
                break

        baseline = baselines.get(op.op_id)
        if baseline is not None and res.success and op.kind != OpKind.STREAM_CANCEL:
            outcome = compare_steps(
                ref_steps=baseline.steps,
                cand_steps=res.steps,
                thresholds=thresholds,
                mode=teacher_forcing_mode,
                is_decode_check=(op.kind == OpKind.DECODE_CHECK),
            )
            if outcome.max_coarse_kl_lower_bound > max_kl:
                max_kl = outcome.max_coarse_kl_lower_bound
            if outcome.max_linf_error > max_linf:
                max_linf = outcome.max_linf_error
            if outcome.bug_class is not None and detected_bug is None:
                detected_bug = outcome.bug_class
                victim_op_id = op.op_id
                first_divergent_pos = outcome.first_divergent_pos
                margin_at_flip = outcome.margin_at_flip
                diagnostics["outcome"] = outcome.diagnostics

    return ScheduleEvaluation(
        schedule=schedule,
        results=results,
        transition_key=transition_key,
        max_coarse_kl=max_kl,
        max_linf=max_linf,
        http_4xx_skipped=http_4xx_skipped,
        bug_class=detected_bug,
        victim_op_id=victim_op_id,
        first_divergent_pos=first_divergent_pos,
        margin_at_flip=margin_at_flip,
        diagnostics=diagnostics,
    )


class FuzzController:
    """Coordinates Phase A oracle capture and Phase B coverage-guided stress fuzzing."""

    def __init__(
        self,
        config: KvfuzzConfig,
        oracle_adapter: EngineAdapter,
        stress_adapter: EngineAdapter,
        storage: KvfuzzStorage,
        executor: ScheduleExecutor | None = None,
    ) -> None:
        self.config = config
        self.oracle_adapter = oracle_adapter
        self.stress_adapter = stress_adapter
        self.storage = storage
        self.executor = executor or ScheduleExecutor(
            request_timeout_s=config.watchdog.request_timeout_s
        )
        self.corpus = CoverageCorpus()

    async def run_campaign(
        self,
        num_schedules: int | None = None,
        on_bug: Callable[[ScheduleEvaluation], Awaitable[None]] | None = None,
    ) -> list[ScheduleEvaluation]:
        """Run the full Phase A -> Phase B fuzzing campaign."""
        total = num_schedules if num_schedules is not None else self.config.fuzz.num_schedules
        base_seed = self.config.fuzz.seed
        rng = random.Random(base_seed)

        caps = await self.stress_adapter.probe_capabilities()
        env_fp = compute_engine_env_fingerprint(
            env=self.config.engine.env,
            extra_args=self.config.engine.extra_args,
            command=self.config.engine.command,
        )
        oracle_mgr = OracleBaselineManager(
            storage=self.storage,
            engine=self.config.engine.kind,
            model=self.config.engine.model,
            teacher_forcing_mode=caps.teacher_forcing_mode,
            engine_env_fingerprint=env_fp,
        )

        findings: list[ScheduleEvaluation] = []
        seed_phase_count = max(1, min(5, total // 4))

        async with httpx.AsyncClient() as oracle_client, httpx.AsyncClient() as stress_client:
            async def _oracle_exec(op: ScheduledOp) -> OpExecutionResult:
                return await self.oracle_adapter.execute_op(op, oracle_client)

            for i in range(total):
                iter_seed = base_seed + i
                if i < seed_phase_count or self.corpus.size == 0:
                    schedule = build_seed_schedule(
                        seed=iter_seed,
                        ops_per_schedule=self.config.fuzz.ops_per_schedule,
                        block_size=self.config.engine.block_size,
                        schedule_id=f"sched_{base_seed}_{i}",
                        max_model_len=self.config.engine.max_model_len,
                        stress_parallel=self.config.fuzz.max_concurrency,
                    )
                else:
                    parent = self.corpus.select_parent(rng)
                    assert parent is not None
                    schedule = mutate_schedule(
                        parent,
                        seed=iter_seed,
                        block_size=self.config.engine.block_size,
                        schedule_id=f"sched_{base_seed}_{i}",
                        max_model_len=self.config.engine.max_model_len,
                        stress_parallel=self.config.fuzz.max_concurrency,
                    )

                # Phase A: clean oracle baseline capture
                baselines = await oracle_mgr.capture_schedule_baselines(schedule, _oracle_exec)

                # Phase B: concurrent stress execution
                await self.stress_adapter.reset_state()
                results = await self.executor.execute_schedule(
                    self.stress_adapter,
                    schedule,
                    max_concurrency=self.config.fuzz.max_concurrency,
                    client=stress_client,
                )
                metrics = await self.stress_adapter.scrape_metrics()

                evaluation = evaluate_schedule_results(
                    schedule=schedule,
                    results=results,
                    baselines=baselines,
                    thresholds=self.config.oracle,
                    teacher_forcing_mode=caps.teacher_forcing_mode,
                    metrics=metrics,
                )

                retained = self.corpus.record(
                    schedule,
                    evaluation.transition_key,
                    evaluation.max_coarse_kl,
                )
                if retained:
                    await self.storage.save_corpus_schedule(
                        schedule=schedule,
                        peak_coarse_kl=evaluation.max_coarse_kl,
                    )
                await self.storage.upsert_coverage_transition(
                    transition_key=evaluation.transition_key.model_dump_json(),
                    schedule_id=schedule.schedule_id,
                    peak_coarse_kl=evaluation.max_coarse_kl,
                )

                if evaluation.bug_class is not None:
                    findings.append(evaluation)
                    if on_bug is not None:
                        await on_bug(evaluation)

        return findings
