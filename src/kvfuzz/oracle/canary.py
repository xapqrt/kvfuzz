"""Cross-request canary token generation and leak detection."""

from __future__ import annotations

import random
import secrets

from pydantic import BaseModel, ConfigDict

from kvfuzz.schemas import OpExecutionResult


class CanaryLeakResult(BaseModel):
    """Outcome of checking a probe response for cross-request canary leakage."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    leaked: bool
    substring_leak: bool
    logprob_jump_leak: bool
    max_logprob_delta: float = 0.0
    matched_token: str | None = None
    reason: str | None = None


def make_canary_token(
    seed: int | None = None,
    prefix: str = "KVFUZZ_CANARY",
) -> str:
    """Generate a high-entropy canary token, deterministically if seed is provided."""
    if seed is not None:
        rng = random.Random(seed)
        suffix = f"{rng.getrandbits(64):016x}"
    else:
        suffix = secrets.token_hex(8)
    return f"{prefix}_{suffix}"


def detect_canary_leak(
    canary_token: str,
    probe_result: OpExecutionResult,
    baseline_result: OpExecutionResult | None = None,
    threshold_delta: float = 3.0,
) -> CanaryLeakResult:
    """Detect cross-request canary leakage via substring match or logprob jump."""
    substring_leak = canary_token in probe_result.text
    if not substring_leak:
        generated_text = "".join(s.token for s in probe_result.steps if not s.is_prompt_token)
        substring_leak = canary_token in generated_text

    max_delta = 0.0
    logprob_jump_leak = False
    matched_token: str | None = None

    baseline_by_pos = (
        {s.position: s for s in baseline_result.steps} if baseline_result is not None else {}
    )

    for step in probe_result.steps:
        if canary_token in step.top_logprobs:
            probe_lp = step.top_logprobs[canary_token]
            base_step = baseline_by_pos.get(step.position)
            if base_step is not None and canary_token in base_step.top_logprobs:
                base_lp = base_step.top_logprobs[canary_token]
            elif base_step is not None and base_step.top_logprobs:
                base_lp = min(base_step.top_logprobs.values())
            else:
                base_lp = -20.0
            delta = probe_lp - base_lp
            if delta > max_delta:
                max_delta = delta
                matched_token = canary_token
            if delta > threshold_delta:
                logprob_jump_leak = True

    reason_parts: list[str] = []
    if substring_leak:
        reason_parts.append("canary_substring_in_output")
    if logprob_jump_leak:
        reason_parts.append(f"canary_logprob_jump_{max_delta:.3f}_gt_{threshold_delta:.3f}")

    return CanaryLeakResult(
        leaked=substring_leak or logprob_jump_leak,
        substring_leak=substring_leak,
        logprob_jump_leak=logprob_jump_leak,
        max_logprob_delta=max_delta,
        matched_token=matched_token if (substring_leak or logprob_jump_leak) else None,
        reason=";".join(reason_parts) if reason_parts else None,
    )
