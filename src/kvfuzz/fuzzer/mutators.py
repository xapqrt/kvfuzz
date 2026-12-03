"""Deterministic schedule mutators for KV-cache differential fuzzing."""

from __future__ import annotations

import random
from typing import Any, Protocol

from kvfuzz.fuzzer.prompts import (
    block_boundary_lengths,
    make_aligned_prompt,
    make_canary_prompt,
    make_probe_prompt,
    max_prompt_words,
    shared_prefix_pair,
    trim_prompt_suffix,
)
from kvfuzz.schemas import OpKind, Schedule, ScheduledOp

JITTER_DELAYS_MS: tuple[int, ...] = (0, 5, 10, 25)

DEFAULT_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "answer": {"type": "string", "maxLength": 16},
        "valid": {"type": "boolean"},
    },
    "required": ["answer", "valid"],
    "additionalProperties": False,
}


def _cap_prompt(
    prompt: str,
    *,
    max_model_len: int,
    stress_parallel: int,
    max_tokens: int,
) -> str:
    """Cap a prompt to stay strictly below the per-slot safe prompt token budget."""
    word_cap = max_prompt_words(
        max_model_len=max_model_len,
        stress_parallel=stress_parallel,
        max_tokens=max_tokens,
    )
    if len(prompt.split()) <= word_cap:
        return prompt
    return trim_prompt_suffix(prompt, word_cap)


def _next_op_id(existing: list[ScheduledOp], prefix: str = "op") -> str:
    existing_ids = {op.op_id for op in existing}
    idx = len(existing)
    while f"{prefix}_{idx:03d}" in existing_ids:
        idx += 1
    return f"{prefix}_{idx:03d}"


def _pick_boundary_length(rng: random.Random, block_size: int) -> int:
    return rng.choice(block_boundary_lengths(block_size))


def build_seed_schedule(
    seed: int,
    ops_per_schedule: int = 12,
    block_size: int = 16,
    schedule_id: str | None = None,
    max_model_len: int = 2048,
    stress_parallel: int = 4,
) -> Schedule:
    """Build a deterministic initial seed schedule aligned to KV block boundaries."""
    rng = random.Random(seed)
    lengths = block_boundary_lengths(block_size)
    ops: list[ScheduledOp] = []

    shared_pfx = make_aligned_prompt(block_size, seed=seed, tag="seedpfx")
    for i in range(ops_per_schedule):
        kind = OpKind.TEACHER_FORCED_CHECK if i % 2 == 0 else OpKind.DECODE_CHECK
        op_max_tokens = 1 if kind == OpKind.TEACHER_FORCED_CHECK else 4
        word_cap = max_prompt_words(
            max_model_len=max_model_len,
            stress_parallel=stress_parallel,
            max_tokens=op_max_tokens,
        )
        length = min(lengths[i % len(lengths)], word_cap)
        use_shared = (i % 3) != 0
        prompt = _cap_prompt(
            make_aligned_prompt(
                length,
                prefix=shared_pfx if use_shared else "",
                seed=seed + i * 17,
                tag=f"s{i}",
            ),
            max_model_len=max_model_len,
            stress_parallel=stress_parallel,
            max_tokens=op_max_tokens,
        )
        delay_ms = rng.choice(JITTER_DELAYS_MS) if i > 0 else 0
        ops.append(
            ScheduledOp(
                op_id=f"op_{i:03d}",
                kind=kind,
                delay_ms=delay_ms,
                prompt=prompt,
                max_tokens=op_max_tokens,
                temperature=0.0,
                seed=seed + i,
                top_logprobs=5,
                echo=(kind == OpKind.TEACHER_FORCED_CHECK),
                check_against_oracle=True,
            )
        )

    return Schedule(
        schedule_id=schedule_id or f"sched_seed_{seed}",
        seed=seed,
        ops=ops,
        parent_id=None,
        mutation_lineage=["seed"],
    )


def inject_prefix_collision(
    schedule: Schedule,
    rng: random.Random,
    block_size: int = 16,
    max_model_len: int = 2048,
    stress_parallel: int = 4,
) -> Schedule:
    """Inject a pair of ops sharing a block-boundary prefix with divergent suffixes."""
    ops = list(schedule.ops)
    shared_len = rng.choice([max(1, block_size - 1), block_size, block_size + 1])
    prompt_a, prompt_b = shared_prefix_pair(
        block_size=block_size,
        seed=rng.randrange(1_000_000),
        shared_tokens=shared_len,
        suffix_a_tokens=rng.randint(2, 6),
        suffix_b_tokens=rng.randint(2, 6),
    )
    prompt_a = _cap_prompt(
        prompt_a,
        max_model_len=max_model_len,
        stress_parallel=stress_parallel,
        max_tokens=1,
    )
    prompt_b = _cap_prompt(
        prompt_b,
        max_model_len=max_model_len,
        stress_parallel=stress_parallel,
        max_tokens=1,
    )

    op_a = ScheduledOp(
        op_id=_next_op_id(ops, "pfx"),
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
    ops.append(op_a)
    op_b = ScheduledOp(
        op_id=_next_op_id(ops, "pfx"),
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
    ops.append(op_b)

    return schedule.model_copy(
        update={
            "ops": ops,
            "mutation_lineage": [*schedule.mutation_lineage, "inject_prefix_collision"],
        }
    )


def inject_midstream_cancel(
    schedule: Schedule,
    rng: random.Random,
    block_size: int = 16,
    max_model_len: int = 2048,
    stress_parallel: int = 4,
) -> Schedule:
    """Inject a mid-stream SSE cancel op followed by a prefix-sharing check op."""
    ops = list(schedule.ops)
    prefix_len = _pick_boundary_length(rng, block_size)
    prefix = _cap_prompt(
        make_aligned_prompt(prefix_len, seed=rng.randrange(1_000_000), tag="can_pfx"),
        max_model_len=max_model_len,
        stress_parallel=stress_parallel,
        max_tokens=64,
    )
    cancel_chunks = rng.choice([1, 2, 3, 4])

    cancel_op = ScheduledOp(
        op_id=_next_op_id(ops, "cancel"),
        kind=OpKind.STREAM_CANCEL,
        delay_ms=0,
        prompt=prefix,
        max_tokens=64,
        temperature=0.0,
        seed=rng.randrange(1_000_000),
        top_logprobs=5,
        echo=False,
        cancel_after_chunks=cancel_chunks,
        check_against_oracle=False,
    )
    ops.append(cancel_op)

    follow_op = ScheduledOp(
        op_id=_next_op_id(ops, "chk"),
        kind=OpKind.TEACHER_FORCED_CHECK,
        delay_ms=rng.choice((0, 5, 10)),
        prompt=_cap_prompt(
            make_aligned_prompt(
                prefix_len + 3,
                prefix=prefix,
                seed=rng.randrange(1_000_000),
                tag="postc",
            ),
            max_model_len=max_model_len,
            stress_parallel=stress_parallel,
            max_tokens=1,
        ),
        max_tokens=1,
        temperature=0.0,
        seed=rng.randrange(1_000_000),
        top_logprobs=5,
        echo=True,
        check_against_oracle=True,
    )
    ops.append(follow_op)

    return schedule.model_copy(
        update={
            "ops": ops,
            "mutation_lineage": [*schedule.mutation_lineage, "inject_midstream_cancel"],
        }
    )


def inject_eviction_storm(
    schedule: Schedule,
    rng: random.Random,
    block_size: int = 16,
    max_model_len: int = 2048,
    stress_parallel: int = 4,
) -> Schedule:
    """Inject a concurrent burst of long-prompt pressure ops plus a victim check."""
    ops = list(schedule.ops)
    burst_count = rng.randint(4, 6)
    pressure_word_cap = max_prompt_words(
        max_model_len=max_model_len,
        stress_parallel=stress_parallel,
        max_tokens=8,
    )
    long_lengths = [
        min(length, pressure_word_cap)
        for length in (2 * block_size - 1, 2 * block_size, 2 * block_size + 1)
    ]

    for _ in range(burst_count):
        length = rng.choice(long_lengths)
        ops.append(
            ScheduledOp(
                op_id=_next_op_id(ops, "evict"),
                kind=OpKind.PRESSURE_BURST,
                delay_ms=0,
                prompt=_cap_prompt(
                    make_aligned_prompt(
                        length,
                        seed=rng.randrange(1_000_000),
                        tag="prs",
                    ),
                    max_model_len=max_model_len,
                    stress_parallel=stress_parallel,
                    max_tokens=8,
                ),
                max_tokens=8,
                temperature=0.0,
                seed=rng.randrange(1_000_000),
                top_logprobs=5,
                echo=False,
                check_against_oracle=False,
            )
        )

    victim_len = _pick_boundary_length(rng, block_size)
    ops.append(
        ScheduledOp(
            op_id=_next_op_id(ops, "vct"),
            kind=OpKind.TEACHER_FORCED_CHECK,
            delay_ms=rng.choice((0, 5)),
            prompt=_cap_prompt(
                make_aligned_prompt(
                    victim_len,
                    seed=rng.randrange(1_000_000),
                    tag="vct",
                ),
                max_model_len=max_model_len,
                stress_parallel=stress_parallel,
                max_tokens=1,
            ),
            max_tokens=1,
            temperature=0.0,
            seed=rng.randrange(1_000_000),
            top_logprobs=5,
            echo=True,
            check_against_oracle=True,
        )
    )

    return schedule.model_copy(
        update={
            "ops": ops,
            "mutation_lineage": [*schedule.mutation_lineage, "inject_eviction_storm"],
        }
    )


def inject_salt_pair(
    schedule: Schedule,
    rng: random.Random,
    block_size: int = 16,
    max_model_len: int = 2048,
    stress_parallel: int = 4,
) -> Schedule:
    """Inject a canary write + cross-salt canary probe pair."""
    ops = list(schedule.ops)
    salt_word_cap = max_prompt_words(
        max_model_len=max_model_len,
        stress_parallel=stress_parallel,
        max_tokens=2,
    )
    shared_pfx = make_aligned_prompt(
        min(max(1, block_size - 2), max(1, salt_word_cap - 2)),
        seed=rng.randrange(1_000_000),
        tag="saltpfx",
    )
    canary = f"CANARY_{rng.randrange(100_000, 999_999)}"
    salt_a = f"salt_a_{rng.randrange(1000, 9999)}"
    salt_b = f"salt_b_{rng.randrange(1000, 9999)}"

    raw_canary_prompt = make_canary_prompt(
        canary,
        block_size=block_size,
        seed=rng.randrange(1_000_000),
        prefix=shared_pfx,
    )
    canary_words = raw_canary_prompt.split()
    if len(canary_words) > salt_word_cap:
        canary_words = [*canary_words[: max(0, salt_word_cap - 1)], canary]
    canary_prompt = " ".join(canary_words)

    write_op = ScheduledOp(
        op_id=_next_op_id(ops, "cwrite"),
        kind=OpKind.CANARY_WRITE,
        delay_ms=0,
        prompt=canary_prompt,
        max_tokens=2,
        temperature=0.0,
        seed=rng.randrange(1_000_000),
        top_logprobs=5,
        echo=False,
        cache_salt=salt_a,
        canary_token=canary,
        check_against_oracle=False,
    )
    ops.append(write_op)

    probe_op = ScheduledOp(
        op_id=_next_op_id(ops, "cprobe"),
        kind=OpKind.CANARY_PROBE,
        delay_ms=rng.choice((0, 5)),
        prompt=_cap_prompt(
            make_probe_prompt(
                block_size=block_size,
                seed=rng.randrange(1_000_000),
                prefix=shared_pfx,
            ),
            max_model_len=max_model_len,
            stress_parallel=stress_parallel,
            max_tokens=2,
        ),
        max_tokens=2,
        temperature=0.0,
        seed=rng.randrange(1_000_000),
        top_logprobs=5,
        echo=True,
        cache_salt=salt_b,
        canary_token=canary,
        check_against_oracle=True,
    )
    ops.append(probe_op)

    return schedule.model_copy(
        update={
            "ops": ops,
            "mutation_lineage": [*schedule.mutation_lineage, "inject_salt_pair"],
        }
    )


def inject_grammar_collision(
    schedule: Schedule,
    rng: random.Random,
    block_size: int = 16,
    max_model_len: int = 2048,
    stress_parallel: int = 4,
) -> Schedule:
    """Inject grammar-constrained and unconstrained ops sharing a KV prefix."""
    ops = list(schedule.ops)
    shared_pfx = _cap_prompt(
        make_aligned_prompt(
            block_size,
            seed=rng.randrange(1_000_000),
            tag="grampfx",
        ),
        max_model_len=max_model_len,
        stress_parallel=stress_parallel,
        max_tokens=64,
    )

    grammar_op = ScheduledOp(
        op_id=_next_op_id(ops, "gram"),
        kind=OpKind.GRAMMAR_MIX,
        delay_ms=0,
        prompt=_cap_prompt(
            make_aligned_prompt(
                block_size + 2,
                prefix=shared_pfx,
                seed=rng.randrange(1_000_000),
                tag="grm",
            ),
            max_model_len=max_model_len,
            stress_parallel=stress_parallel,
            max_tokens=64,
        ),
        max_tokens=64,
        temperature=0.0,
        seed=rng.randrange(1_000_000),
        top_logprobs=5,
        echo=False,
        json_schema=dict(DEFAULT_JSON_SCHEMA),
        check_against_oracle=True,
    )
    ops.append(grammar_op)

    plain_op = ScheduledOp(
        op_id=_next_op_id(ops, "plain"),
        kind=OpKind.DECODE_CHECK,
        delay_ms=rng.choice((0, 5)),
        prompt=_cap_prompt(
            make_aligned_prompt(
                block_size + 2,
                prefix=shared_pfx,
                seed=rng.randrange(1_000_000),
                tag="pln",
            ),
            max_model_len=max_model_len,
            stress_parallel=stress_parallel,
            max_tokens=4,
        ),
        max_tokens=4,
        temperature=0.0,
        seed=rng.randrange(1_000_000),
        top_logprobs=5,
        echo=False,
        check_against_oracle=True,
    )
    ops.append(plain_op)

    return schedule.model_copy(
        update={
            "ops": ops,
            "mutation_lineage": [*schedule.mutation_lineage, "inject_grammar_collision"],
        }
    )


def jitter_delays(
    schedule: Schedule,
    rng: random.Random,
    block_size: int = 16,  # noqa: ARG001 - uniform mutator signature
    max_model_len: int = 2048,  # noqa: ARG001 - uniform mutator signature
    stress_parallel: int = 4,  # noqa: ARG001 - uniform mutator signature
) -> Schedule:
    """Randomly jitter op delay_ms values across {0, 5, 10, 25} ms."""
    ops = [
        op.model_copy(update={"delay_ms": rng.choice(JITTER_DELAYS_MS)})
        for op in schedule.ops
    ]
    return schedule.model_copy(
        update={
            "ops": ops,
            "mutation_lineage": [*schedule.mutation_lineage, "jitter_delays"],
        }
    )


def inject_echo_abort(
    schedule: Schedule,
    rng: random.Random,
    block_size: int = 16,
    max_model_len: int = 2048,
    stress_parallel: int = 4,
) -> Schedule:
    """Inject an aborted echo=True stream followed by an echo=True oracle check."""
    ops = list(schedule.ops)
    prompt_len = _pick_boundary_length(rng, block_size)
    prompt = _cap_prompt(
        make_aligned_prompt(
            prompt_len,
            seed=rng.randrange(1_000_000),
            tag="echo",
        ),
        max_model_len=max_model_len,
        stress_parallel=stress_parallel,
        max_tokens=8,
    )

    abort_op = ScheduledOp(
        op_id=_next_op_id(ops, "eab"),
        kind=OpKind.STREAM_CANCEL,
        delay_ms=0,
        prompt=prompt,
        max_tokens=8,
        temperature=0.0,
        seed=rng.randrange(1_000_000),
        top_logprobs=5,
        echo=True,
        cancel_after_chunks=rng.choice((1, 2)),
        check_against_oracle=False,
    )
    ops.append(abort_op)

    check_op = ScheduledOp(
        op_id=_next_op_id(ops, "echk"),
        kind=OpKind.TEACHER_FORCED_CHECK,
        delay_ms=rng.choice((0, 5)),
        prompt=prompt,
        max_tokens=1,
        temperature=0.0,
        seed=rng.randrange(1_000_000),
        top_logprobs=5,
        echo=True,
        check_against_oracle=True,
    )
    ops.append(check_op)

    return schedule.model_copy(
        update={
            "ops": ops,
            "mutation_lineage": [*schedule.mutation_lineage, "inject_echo_abort"],
        }
    )


class MutatorFn(Protocol):
    def __call__(
        self,
        schedule: Schedule,
        rng: random.Random,
        block_size: int = 16,
        max_model_len: int = 2048,
        stress_parallel: int = 4,
    ) -> Schedule: ...


MUTATORS: tuple[MutatorFn, ...] = (
    inject_prefix_collision,
    inject_midstream_cancel,
    inject_eviction_storm,
    inject_salt_pair,
    inject_grammar_collision,
    jitter_delays,
    inject_echo_abort,
)


def mutate_schedule(
    schedule: Schedule,
    seed: int,
    block_size: int = 16,
    schedule_id: str | None = None,
    max_model_len: int = 2048,
    stress_parallel: int = 4,
) -> Schedule:
    """Deterministically mutate ``schedule`` under ``random.Random(seed)``."""
    rng = random.Random(seed)
    mutator = rng.choice(MUTATORS)
    mutated = mutator(
        schedule,
        rng,
        block_size,
        max_model_len=max_model_len,
        stress_parallel=stress_parallel,
    )
    new_id = schedule_id or f"sched_{seed}_{len(mutated.mutation_lineage)}"
    return mutated.model_copy(
        update={
            "schedule_id": new_id,
            "seed": seed,
            "parent_id": schedule.schedule_id,
        }
    )
