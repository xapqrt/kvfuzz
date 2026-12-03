"""Pydantic v2 configuration models and YAML loader for kvfuzz."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from kvfuzz.schemas import EngineKind


class EngineProfileConfig(BaseModel):
    """Engine launch and runtime parameters."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: EngineKind
    model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    host: str = "127.0.0.1"
    oracle_port: int = 18000
    stress_port: int = 18001
    command: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    block_size: int = 16
    max_model_len: int = 512
    startup_timeout_s: float = 120.0
    extra_args: list[str] = Field(default_factory=list)


class OracleThresholds(BaseModel):
    """Differential oracle divergence thresholds."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    threshold_kl: float = 0.05
    threshold_linf: float = 0.40
    margin_flip_min: float = 0.05
    canary_logprob_delta: float = 3.0


class FuzzConfig(BaseModel):
    """Fuzzer campaign, mutation, and minimization settings."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seed: int = 42
    num_schedules: int = 50
    ops_per_schedule: int = 12
    max_concurrency: int = 4
    db_path: str = "kvfuzz_corpus.db"
    artifacts_dir: str = "artifacts"
    repro_trials: int = 3
    minimize_repro_trials: int = 2


class WatchdogConfig(BaseModel):
    """Process health and memory watchdog settings."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rss_limit_mb: int = 10240
    health_timeout_s: float = 15.0
    poll_interval_s: float = 1.0
    request_timeout_s: float = 30.0


class KvfuzzConfig(BaseModel):
    """Top-level kvfuzz configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    engine: EngineProfileConfig
    oracle: OracleThresholds = Field(default_factory=OracleThresholds)
    fuzz: FuzzConfig = Field(default_factory=FuzzConfig)
    watchdog: WatchdogConfig = Field(default_factory=WatchdogConfig)


def load_config(path: str | Path) -> KvfuzzConfig:
    """Load and validate a KvfuzzConfig from a YAML file."""
    config_path = Path(path)
    raw: Any = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if raw is None:
        raw = {}
    return KvfuzzConfig.model_validate(raw)
