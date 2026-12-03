"""Deterministic block-boundary-aligned prompt generators for kvfuzz."""

from __future__ import annotations

import random


def compute_safe_prompt_token_cap(
    max_model_len: int = 2048,
    stress_parallel: int = 4,
    max_tokens: int = 64,
) -> int:
    """Compute per-slot safe prompt token budget."""
    per_slot_ctx = max_model_len // max(1, stress_parallel)
    return max(32, per_slot_ctx - max_tokens - 32)


def max_prompt_words(
    max_model_len: int = 2048,
    stress_parallel: int = 4,
    max_tokens: int = 64,
) -> int:
    """Return conservative max whitespace-delimited words for a prompt (1.5 BPE tokens/word)."""
    safe_prompt_token_cap = compute_safe_prompt_token_cap(
        max_model_len=max_model_len,
        stress_parallel=stress_parallel,
        max_tokens=max_tokens,
    )
    return max(1, int(safe_prompt_token_cap / 1.5))


def block_boundary_lengths(block_size: int = 16) -> list[int]:
    """Return token lengths around 1x and 2x KV-cache block boundaries."""
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    candidates = [
        block_size - 1,
        block_size,
        block_size + 1,
        2 * block_size - 1,
        2 * block_size,
        2 * block_size + 1,
    ]
    return [length for length in candidates if length > 0]


def make_aligned_prompt(
    num_tokens: int,
    *,
    prefix: str = "",
    seed: int = 0,
    tag: str = "tok",
) -> str:
    """Build a deterministic prompt with exact 1:1 whitespace-token alignment.

    Every whitespace-delimited word is an alphanumeric token so
    ``len(prompt.split()) == num_tokens``.
    """
    if num_tokens < 0:
        raise ValueError(f"num_tokens must be non-negative, got {num_tokens}")
    if num_tokens == 0:
        return ""

    prefix_tokens = prefix.split() if prefix.strip() else []
    if len(prefix_tokens) >= num_tokens:
        return " ".join(prefix_tokens[:num_tokens])

    rng = random.Random(seed)
    tokens = list(prefix_tokens)
    while len(tokens) < num_tokens:
        idx = len(tokens)
        salt = rng.randrange(1000)
        tokens.append(f"{tag}{idx:03d}_{salt:03d}")
    return " ".join(tokens)


def generate_boundary_prompts(block_size: int = 16, seed: int = 42) -> list[str]:
    """Generate one deterministic prompt for each block-boundary length."""
    prompts: list[str] = []
    for i, length in enumerate(block_boundary_lengths(block_size)):
        prompts.append(
            make_aligned_prompt(length, seed=seed + i, tag="b")
        )
    return prompts


def shared_prefix_pair(
    block_size: int = 16,
    seed: int = 42,
    shared_tokens: int | None = None,
    suffix_a_tokens: int = 4,
    suffix_b_tokens: int = 4,
) -> tuple[str, str]:
    """Return two prompts sharing an exact block-aligned prefix and divergent suffixes."""
    prefix_len = shared_tokens if shared_tokens is not None else block_size
    prefix = make_aligned_prompt(prefix_len, seed=seed, tag="pfx")
    prompt_a = make_aligned_prompt(
        prefix_len + suffix_a_tokens,
        prefix=prefix,
        seed=seed + 101,
        tag="sfa",
    )
    prompt_b = make_aligned_prompt(
        prefix_len + suffix_b_tokens,
        prefix=prefix,
        seed=seed + 202,
        tag="sfb",
    )
    return prompt_a, prompt_b


def make_canary_prompt(
    canary_token: str,
    block_size: int = 16,
    seed: int = 42,
    prefix: str = "",
) -> str:
    """Build a block-boundary-aligned prompt embedding a distinct canary token."""
    target_len = max(block_size, len(prefix.split()) + 2)
    base = make_aligned_prompt(target_len - 1, prefix=prefix, seed=seed, tag="can")
    tokens = base.split()
    tokens.append(canary_token)
    return " ".join(tokens)


def make_probe_prompt(
    block_size: int = 16,
    seed: int = 42,
    prefix: str = "",
) -> str:
    """Build a block-boundary-aligned probe prompt sharing an optional prefix."""
    target_len = max(block_size, len(prefix.split()) + 2)
    return make_aligned_prompt(target_len, prefix=prefix, seed=seed + 77, tag="prb")


def trim_prompt_suffix(prompt: str, new_token_count: int) -> str:
    """Trim a whitespace-aligned prompt to ``new_token_count`` tokens."""
    if new_token_count <= 0:
        return ""
    tokens = prompt.split()
    return " ".join(tokens[:new_token_count])
