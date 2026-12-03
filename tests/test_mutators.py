"""Tests for fuzzer prompts, deterministic mutators, and coverage corpus."""

from __future__ import annotations

import random

from kvfuzz.fuzzer.coverage import (
    CoverageCorpus,
    TransitionKey,
    concurrency_bucket,
    extract_transition_key,
)
from kvfuzz.fuzzer.mutators import (
    DEFAULT_JSON_SCHEMA,
    JITTER_DELAYS_MS,
    build_seed_schedule,
    inject_echo_abort,
    inject_eviction_storm,
    inject_grammar_collision,
    inject_midstream_cancel,
    inject_prefix_collision,
    inject_salt_pair,
    jitter_delays,
    mutate_schedule,
)
from kvfuzz.fuzzer.prompts import (
    block_boundary_lengths,
    compute_safe_prompt_token_cap,
    generate_boundary_prompts,
    make_aligned_prompt,
    max_prompt_words,
    shared_prefix_pair,
    trim_prompt_suffix,
)
from kvfuzz.schemas import OpExecutionResult, OpKind


def test_block_boundary_alignment() -> None:
    """Prompts align 1:1 with whitespace tokens at all 6 boundary offsets."""
    block_size = 16
    expected = [15, 16, 17, 31, 32, 33]
    assert block_boundary_lengths(block_size) == expected

    prompts = generate_boundary_prompts(block_size=block_size, seed=7)
    assert len(prompts) == 6
    for prompt, target_len in zip(prompts, expected, strict=True):
        tokens = prompt.split()
        assert len(tokens) == target_len
        assert prompt == " ".join(tokens)


def test_aligned_prompt_with_prefix_and_trim() -> None:
    """make_aligned_prompt preserves prefix tokens and trims cleanly."""
    p_a, p_b = shared_prefix_pair(block_size=8, seed=11, shared_tokens=8)
    toks_a = p_a.split()
    toks_b = p_b.split()
    assert toks_a[:8] == toks_b[:8]
    assert toks_a[8:] != toks_b[8:]
    assert trim_prompt_suffix(p_a, 8) == " ".join(toks_a[:8])
    assert make_aligned_prompt(0) == ""


def test_seed_and_mutators_deterministic() -> None:
    """Seed schedule and all mutators are 100% deterministic under a fixed seed."""
    s1 = build_seed_schedule(seed=123, ops_per_schedule=8, block_size=16)
    s2 = build_seed_schedule(seed=123, ops_per_schedule=8, block_size=16)
    assert s1 == s2
    assert len(s1.ops) == 8

    for mutator in (
        inject_prefix_collision,
        inject_midstream_cancel,
        inject_eviction_storm,
        inject_salt_pair,
        inject_grammar_collision,
        jitter_delays,
        inject_echo_abort,
    ):
        m1 = mutator(s1, random.Random(999), 16)
        m2 = mutator(s2, random.Random(999), 16)
        assert m1 == m2
        assert len(m1.mutation_lineage) == len(s1.mutation_lineage) + 1

    ms1 = mutate_schedule(s1, seed=555, block_size=16)
    ms2 = mutate_schedule(s2, seed=555, block_size=16)
    assert ms1 == ms2
    assert ms1.parent_id == s1.schedule_id

    jittered = jitter_delays(s1, random.Random(42))
    assert all(op.delay_ms in JITTER_DELAYS_MS for op in jittered.ops)


def test_mutator_op_semantics() -> None:
    """Specialized mutators inject expected OpKinds and fields."""
    base = build_seed_schedule(seed=1, ops_per_schedule=2, block_size=16)

    cancelled = inject_midstream_cancel(base, random.Random(2), 16)
    cancel_ops = [op for op in cancelled.ops if op.kind == OpKind.STREAM_CANCEL]
    assert len(cancel_ops) == 1
    assert cancel_ops[0].cancel_after_chunks in {1, 2, 3, 4}

    salted = inject_salt_pair(base, random.Random(3), 16)
    writes = [op for op in salted.ops if op.kind == OpKind.CANARY_WRITE]
    probes = [op for op in salted.ops if op.kind == OpKind.CANARY_PROBE]
    assert len(writes) == 1 and len(probes) == 1
    assert writes[0].cache_salt != probes[0].cache_salt
    assert writes[0].canary_token == probes[0].canary_token
    assert writes[0].canary_token in writes[0].prompt.split()

    gram = inject_grammar_collision(base, random.Random(4), 16)
    assert any(op.kind == OpKind.GRAMMAR_MIX and op.json_schema is not None for op in gram.ops)

    echo_ab = inject_echo_abort(base, random.Random(5), 16)
    assert any(op.kind == OpKind.STREAM_CANCEL and op.echo for op in echo_ab.ops)


def test_coverage_corpus_novelty_and_hill_climbing() -> None:
    """CoverageCorpus retains on new TransitionKey or higher peak coarse_kl_lower_bound."""
    corpus = CoverageCorpus()
    s1 = build_seed_schedule(seed=10, ops_per_schedule=4, block_size=16)
    s2 = build_seed_schedule(seed=20, ops_per_schedule=4, block_size=16)
    s3 = build_seed_schedule(seed=30, ops_per_schedule=4, block_size=16)

    key_a = TransitionKey(
        hit_prefix_cache=True,
        triggered_eviction=False,
        triggered_preemption=False,
        had_midstream_cancel=False,
        had_grammar_mix=False,
        max_concurrency_bucket=2,
    )
    key_b = TransitionKey(
        hit_prefix_cache=True,
        triggered_eviction=True,
        triggered_preemption=False,
        had_midstream_cancel=True,
        had_grammar_mix=False,
        max_concurrency_bucket=4,
    )

    assert corpus.record(s1, key_a, 0.02) is True
    assert corpus.size == 1

    # Lower or equal KL for existing key is NOT retained.
    assert corpus.record(s2, key_a, 0.02) is False
    assert corpus.record(s2, key_a, 0.01) is False
    assert corpus.get(key_a) is not None
    assert corpus.get(key_a).schedule == s1  # type: ignore[union-attr]

    # Higher KL for existing key IS retained (hill-climbing).
    assert corpus.record(s2, key_a, 0.08) is True
    assert corpus.size == 1
    assert corpus.best_kl == 0.08
    assert corpus.get(key_a).schedule == s2  # type: ignore[union-attr]

    # Novel TransitionKey IS retained even with low KL.
    assert corpus.record(s3, key_b, 0.001) is True
    assert corpus.size == 2

    parent = corpus.select_parent(random.Random(7))
    assert parent in (s2, s3)


def test_extract_transition_key() -> None:
    """extract_transition_key reflects schedule ops, results, and metrics."""
    base = build_seed_schedule(seed=77, ops_per_schedule=2, block_size=16)
    mutated = inject_grammar_collision(
        inject_midstream_cancel(base, random.Random(1), 16),
        random.Random(2),
        16,
    )
    results = [
        OpExecutionResult(
            op_id=op.op_id,
            kind=op.kind,
            success=True,
            was_concurrent=True,
            cancelled=(op.kind == OpKind.STREAM_CANCEL),
        )
        for op in mutated.ops
    ]
    key = extract_transition_key(
        mutated,
        results,
        metrics={"evictions": 2, "preemptions": 1},
    )
    assert key.had_midstream_cancel is True
    assert key.had_grammar_mix is True
    assert key.triggered_eviction is True
    assert key.triggered_preemption is True
    assert key.max_concurrency_bucket == concurrency_bucket(len(results))


def test_per_slot_prompt_capping_under_2048_parallel_4() -> None:
    """All generated prompts and PRESSURE_BURST stay strictly below per-slot cap."""
    max_model_len = 2048
    stress_parallel = 4
    # per_slot_ctx = 512; for max_tokens=8, cap = 512 - 8 - 32 = 472, max_words = 314
    assert compute_safe_prompt_token_cap(max_model_len, stress_parallel, max_tokens=8) == 472
    assert max_prompt_words(max_model_len, stress_parallel, max_tokens=8) == 314

    # Even with large block_size=512 (2*512+1 = 1025 words), prompts are capped per slot
    sched = build_seed_schedule(
        seed=42,
        ops_per_schedule=6,
        block_size=512,
        max_model_len=max_model_len,
        stress_parallel=stress_parallel,
    )
    storm = inject_eviction_storm(
        sched,
        random.Random(7),
        block_size=512,
        max_model_len=max_model_len,
        stress_parallel=stress_parallel,
    )
    pressure_ops = [op for op in storm.ops if op.kind == OpKind.PRESSURE_BURST]
    assert len(pressure_ops) >= 4
    for op in storm.ops:
        cap = compute_safe_prompt_token_cap(
            max_model_len, stress_parallel, max_tokens=op.max_tokens
        )
        word_cap = max_prompt_words(
            max_model_len, stress_parallel, max_tokens=op.max_tokens
        )
        words = len(op.prompt.split())
        assert words <= word_cap
        assert words * 1.5 <= cap

    # DEFAULT_JSON_SCHEMA constrains answer length and forbids additional properties
    assert DEFAULT_JSON_SCHEMA["properties"]["answer"]["maxLength"] == 16
    assert DEFAULT_JSON_SCHEMA["additionalProperties"] is False
