"""Clean-state oracle baseline capture and SQLite caching."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from collections.abc import Awaitable, Callable, Mapping, Sequence

from kvfuzz.schemas import (
    EngineKind,
    OpExecutionResult,
    OpKind,
    Schedule,
    ScheduledOp,
    TeacherForcingMode,
)
from kvfuzz.storage import KvfuzzStorage

OpExecutor = Callable[[ScheduledOp], Awaitable[OpExecutionResult]]


def compute_engine_env_fingerprint(
    env: Mapping[str, str] | None = None,
    extra_args: Sequence[str] | None = None,
    command: Sequence[str] | None = None,
) -> str:
    """Compute a deterministic fingerprint of engine env invariant flags and server args."""
    env_map = dict(env or {})
    mlx_inv = env_map.get("MLX_BATCH_INVARIANT", os.environ.get("MLX_BATCH_INVARIANT", ""))
    vllm_inv = env_map.get("VLLM_BATCH_INVARIANT", os.environ.get("VLLM_BATCH_INVARIANT", ""))
    payload = {
        "MLX_BATCH_INVARIANT": str(mlx_inv),
        "VLLM_BATCH_INVARIANT": str(vllm_inv),
        "extra_args": list(extra_args or []),
        "command": list(command or []),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class OracleBaselineManager:
    """Captures clean reference traces (concurrency=1) and caches them via KvfuzzStorage."""

    def __init__(
        self,
        storage: KvfuzzStorage,
        engine: EngineKind | str,
        model: str,
        teacher_forcing_mode: TeacherForcingMode,
        engine_env_fingerprint: str = "",
    ) -> None:
        self.storage = storage
        self.engine = str(engine)
        self.model = model
        self.teacher_forcing_mode = teacher_forcing_mode
        self.engine_env_fingerprint = engine_env_fingerprint
        self._lock = asyncio.Lock()

    def make_cache_key(self, op: ScheduledOp) -> str:
        """Compute a deterministic cache key for a ScheduledOp's oracle parameters."""
        payload = {
            "engine": self.engine,
            "model": self.model,
            "teacher_forcing_mode": str(self.teacher_forcing_mode),
            "engine_env_fingerprint": self.engine_env_fingerprint,
            "prompt": op.prompt,
            "max_tokens": op.max_tokens,
            "temperature": op.temperature,
            "seed": op.seed,
            "top_logprobs": op.top_logprobs,
            "echo": self.teacher_forcing_mode == TeacherForcingMode.NATIVE_ECHO,
            "json_schema": op.json_schema,
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def prepare_oracle_op(self, op: ScheduledOp) -> ScheduledOp:
        """Normalize an operation for clean-state, prefix-cache-free oracle execution."""
        use_echo = self.teacher_forcing_mode == TeacherForcingMode.NATIVE_ECHO
        return op.model_copy(
            update={
                "delay_ms": 0,
                "echo": use_echo,
                "cancel_after_chunks": None,
                "cache_salt": None,
            }
        )

    async def get_or_capture(
        self,
        op: ScheduledOp,
        executor: OpExecutor,
    ) -> OpExecutionResult:
        """Return cached oracle baseline or capture a fresh trace at concurrency=1."""
        cache_key = self.make_cache_key(op)
        cached = await self.storage.get_oracle_baseline(
            cache_key,
            engine_env_fingerprint=self.engine_env_fingerprint,
        )
        if cached is not None:
            return cached

        oracle_op = self.prepare_oracle_op(op)
        async with self._lock:
            cached = await self.storage.get_oracle_baseline(
                cache_key,
                engine_env_fingerprint=self.engine_env_fingerprint,
            )
            if cached is not None:
                return cached
            result = await executor(oracle_op)
            if result.success:
                await self.storage.save_oracle_baseline(
                    cache_key=cache_key,
                    engine=self.engine,
                    model=self.model,
                    teacher_forcing_mode=self.teacher_forcing_mode,
                    prompt=op.prompt,
                    result=result,
                    engine_env_fingerprint=self.engine_env_fingerprint,
                )
            return result

    async def capture_schedule_baselines(
        self,
        schedule: Schedule,
        executor: OpExecutor,
    ) -> dict[str, OpExecutionResult]:
        """Capture or load oracle baselines for all oracle-checked ops in a schedule."""
        oracle_kinds = {
            OpKind.TEACHER_FORCED_CHECK,
            OpKind.DECODE_CHECK,
            OpKind.CANARY_PROBE,
        }
        baselines: dict[str, OpExecutionResult] = {}
        for op in schedule.ops:
            if op.check_against_oracle or op.kind in oracle_kinds:
                baselines[op.op_id] = await self.get_or_capture(op, executor)
        return baselines
