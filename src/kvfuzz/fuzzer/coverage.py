"""Coverage-guided transition tracking and coarse-KL hill-climbing corpus."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict

from kvfuzz.schemas import OpExecutionResult, OpKind, Schedule


def concurrency_bucket(max_concurrent: int) -> int:
    """Bucket observed concurrency into coarse regimes (1, 2, 4, 8)."""
    if max_concurrent <= 1:
        return 1
    if max_concurrent <= 3:
        return 2
    if max_concurrent <= 7:
        return 4
    return 8


class TransitionKey(BaseModel):
    """Hashable KV-cache execution regime signature."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    hit_prefix_cache: bool
    triggered_eviction: bool
    triggered_preemption: bool
    had_midstream_cancel: bool
    had_grammar_mix: bool
    max_concurrency_bucket: int


@dataclass
class CorpusEntry:
    """Retained schedule paired with its transition signature and peak KL."""

    schedule: Schedule
    transition_key: TransitionKey
    peak_coarse_kl: float


def extract_transition_key(
    schedule: Schedule,
    results: list[OpExecutionResult],
    metrics: dict[str, Any] | None = None,
) -> TransitionKey:
    """Derive a ``TransitionKey`` from a schedule, its results, and engine metrics."""
    metrics = metrics or {}
    had_midstream_cancel = any(
        op.kind == OpKind.STREAM_CANCEL or r.cancelled
        for op in schedule.ops
        for r in results
        if r.op_id == op.op_id
    ) or any(op.kind == OpKind.STREAM_CANCEL for op in schedule.ops)

    had_grammar_mix = any(
        op.kind == OpKind.GRAMMAR_MIX or op.json_schema is not None
        for op in schedule.ops
    )

    concurrent_count = sum(1 for r in results if r.was_concurrent)
    bucket = concurrency_bucket(max(1, concurrent_count))

    hit_prefix_cache = bool(
        metrics.get("hit_prefix_cache", False)
        or float(metrics.get("prefix_cache_hits", 0)) > 0
        or float(metrics.get("vllm:prefix_cache_hits_total", 0)) > 0
        or float(metrics.get("vllm:prompt_tokens_cached_total", 0)) > 0
        or float(metrics.get("llamacpp:prompt_tokens_cached_total", 0)) > 0
        or _has_shared_prefix(schedule)
    )
    triggered_eviction = bool(
        metrics.get("triggered_eviction", False)
        or float(metrics.get("evictions", 0)) > 0
        or any(op.kind == OpKind.PRESSURE_BURST for op in schedule.ops)
    )
    triggered_preemption = bool(
        metrics.get("triggered_preemption", False)
        or float(metrics.get("preemptions", 0)) > 0
        or float(metrics.get("vllm:num_preemptions_total", 0)) > 0
        or float(metrics.get("llamacpp:requests_deferred", 0)) > 0
    )

    return TransitionKey(
        hit_prefix_cache=hit_prefix_cache,
        triggered_eviction=triggered_eviction,
        triggered_preemption=triggered_preemption,
        had_midstream_cancel=had_midstream_cancel,
        had_grammar_mix=had_grammar_mix,
        max_concurrency_bucket=bucket,
    )


def _has_shared_prefix(schedule: Schedule) -> bool:
    """Return True if at least two ops share a >=4 token prefix."""
    prefixes: set[tuple[str, ...]] = set()
    for op in schedule.ops:
        tokens = op.prompt.split()
        if len(tokens) >= 4:
            pfx = tuple(tokens[:4])
            if pfx in prefixes:
                return True
            prefixes.add(pfx)
    return False


class CoverageCorpus:
    """Retains schedules on novel TransitionKey or new peak coarse_kl_lower_bound."""

    def __init__(self) -> None:
        self._by_key: dict[TransitionKey, CorpusEntry] = {}

    @property
    def size(self) -> int:
        """Number of distinct TransitionKey entries retained."""
        return len(self._by_key)

    @property
    def unique_transitions(self) -> int:
        """Alias for number of distinct TransitionKeys observed."""
        return len(self._by_key)

    @property
    def best_kl(self) -> float:
        """Highest coarse_kl_lower_bound seen across the corpus."""
        if not self._by_key:
            return 0.0
        return max(entry.peak_coarse_kl for entry in self._by_key.values())

    def entries(self) -> list[CorpusEntry]:
        """Return a snapshot list of all retained corpus entries."""
        return list(self._by_key.values())

    def get(self, key: TransitionKey) -> CorpusEntry | None:
        """Look up the retained entry for a given TransitionKey."""
        return self._by_key.get(key)

    def record(
        self,
        schedule: Schedule,
        transition_key: TransitionKey,
        coarse_kl_lower_bound: float,
    ) -> bool:
        """Record a schedule if it hits a new TransitionKey or a new peak KL.

        Returns True if the schedule was retained in the corpus, False otherwise.
        """
        existing = self._by_key.get(transition_key)
        if existing is None or coarse_kl_lower_bound > existing.peak_coarse_kl:
            self._by_key[transition_key] = CorpusEntry(
                schedule=schedule,
                transition_key=transition_key,
                peak_coarse_kl=coarse_kl_lower_bound,
            )
            return True
        return False

    def select_parent(self, rng: random.Random) -> Schedule | None:
        """Select a parent schedule weighted toward higher peak_coarse_kl."""
        if not self._by_key:
            return None
        entries = list(self._by_key.values())
        weights = [max(entry.peak_coarse_kl, 1e-3) + 0.01 for entry in entries]
        chosen = rng.choices(entries, weights=weights, k=1)[0]
        return chosen.schedule
