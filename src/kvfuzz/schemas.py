"""Frozen Pydantic v2 data contracts for kvfuzz."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class TeacherForcingMode(StrEnum):
    """Strategy used by an engine to expose per-token logprobs over a prompt/prefix."""

    NATIVE_ECHO = "native_echo"
    CHECKPOINT_PREFIX = "checkpoint_prefix"


class EngineKind(StrEnum):
    """Supported inference engine backends."""

    VLLM_METAL = "vllm_metal"
    LLAMA_SERVER = "llama_server"
    MLX_LM = "mlx_lm"
    MOCK_BUGGY = "mock_buggy"


class EngineMode(StrEnum):
    """Execution mode for differential testing."""

    ORACLE = "oracle"
    STRESS = "stress"


class EngineCapabilities(BaseModel):
    """Feature flags and teacher-forcing mode supported by an engine adapter."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    supports_echo_logprobs: bool
    supports_cache_salt: bool
    supports_json_schema: bool
    supports_metrics_endpoint: bool
    teacher_forcing_mode: TeacherForcingMode


class OpKind(StrEnum):
    """Operation kinds that can appear in a fuzzing schedule."""

    TEACHER_FORCED_CHECK = "teacher_forced_check"
    DECODE_CHECK = "decode_check"
    STREAM_CANCEL = "stream_cancel"
    PRESSURE_BURST = "pressure_burst"
    CANARY_WRITE = "canary_write"
    CANARY_PROBE = "canary_probe"
    GRAMMAR_MIX = "grammar_mix"


class ScheduledOp(BaseModel):
    """A single scheduled request/action in a fuzzing schedule."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    op_id: str
    kind: OpKind
    delay_ms: int = 0
    prompt: str
    max_tokens: int = 1
    temperature: float = 0.0
    seed: int = 42
    top_logprobs: int = 5
    echo: bool = False
    cancel_after_chunks: int | None = None
    cache_salt: str | None = None
    json_schema: dict[str, Any] | None = None
    canary_token: str | None = None
    check_against_oracle: bool = False


class Schedule(BaseModel):
    """An ordered, timed sequence of operations to execute against an engine."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schedule_id: str
    seed: int
    ops: list[ScheduledOp]
    parent_id: str | None = None
    mutation_lineage: list[str] = Field(default_factory=list)


class TokenLogprobStep(BaseModel):
    """Per-token logprob distribution at a single sequence position."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    position: int
    token: str
    logprob: float
    top_logprobs: dict[str, float]
    is_prompt_token: bool


class OpExecutionResult(BaseModel):
    """Normalized outcome of executing a ScheduledOp against an engine."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    op_id: str
    kind: OpKind
    success: bool
    http_status: int | None = None
    error: str | None = None
    steps: list[TokenLogprobStep] = Field(default_factory=list)
    text: str = ""
    finish_reason: str | None = None
    latency_ms: float = 0.0
    cancelled: bool = False
    was_concurrent: bool = False


class TimingClassification(StrEnum):
    """Reproducibility/timing classification of a detected failure."""

    SEQUENTIAL_STATE_BUG = "sequential_state_bug"
    CONCURRENT_RACE = "concurrent_race"
    STATELESS_SINGLE_OP = "stateless_single_op"
    FLAKY = "flaky"


class BugClass(StrEnum):
    """Taxonomy of differential and stateful KV-cache bugs."""

    NAN_OR_INF_LOGPROB = "nan_or_inf_logprob"
    COARSE_KL_DRIFT = "coarse_kl_drift"
    LINF_LOGPROB_DRIFT = "linf_logprob_drift"
    HIGH_MARGIN_ARGMAX_FLIP = "high_margin_argmax_flip"
    CROSS_REQUEST_CANARY_LEAK = "cross_request_canary_leak"
    GRAMMAR_VIOLATION = "grammar_violation"
    SERVER_CRASH = "server_crash"
    SERVER_HANG = "server_hang"
    HTTP_5XX_ERROR = "http_5xx_error"


class PositionDiff(BaseModel):
    """Oracle vs. stress logprob comparison at a single token position."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    position: int
    ref_token: str
    cand_token: str
    coarse_kl_lower_bound: float
    linf_shared: float
    margin_at_pos: float
    shared_support_size: int
    is_prompt_token: bool


class BugReport(BaseModel):
    """Minimized, reproducible bug artifact produced by kvfuzz."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    bug_id: str
    engine: EngineKind
    engine_version: str
    engine_env_fingerprint: str = ""
    teacher_forcing_mode: TeacherForcingMode
    bug_class: BugClass
    timing_class: TimingClassification
    victim_op_id: str
    first_divergent_pos: int | None
    max_coarse_kl_lower_bound: float
    max_linf_error: float
    margin_at_flip: float | None
    repro_rate: float
    original_op_count: int
    minimized_op_count: int
    schedule: Schedule
    minimized_schedule: Schedule
    diagnostics: dict[str, Any] = Field(default_factory=dict)
