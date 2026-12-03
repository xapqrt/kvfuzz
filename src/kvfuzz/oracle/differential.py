"""Differential oracle comparison and DPI coarse-KL lower bound."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from kvfuzz.config import OracleThresholds
from kvfuzz.schemas import BugClass, PositionDiff, TeacherForcingMode, TokenLogprobStep


class DifferentialOutcome(BaseModel):
    """Result of comparing reference oracle steps against candidate stress steps."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    bug_class: BugClass | None = None
    detected_bugs: list[BugClass] = Field(default_factory=list)
    first_divergent_pos: int | None = None
    max_coarse_kl_lower_bound: float = 0.0
    max_linf_error: float = 0.0
    margin_at_flip: float | None = None
    position_diffs: list[PositionDiff] = Field(default_factory=list)
    diagnostics: dict[str, Any] = Field(default_factory=dict)


def _to_clamped_probs(top_logprobs: Mapping[str, float]) -> dict[str, float]:
    """Convert logprobs to probabilities clamped so total mass <= 1.0."""
    probs: dict[str, float] = {}
    for tok, lp in top_logprobs.items():
        if math.isnan(lp) or math.isinf(lp):
            probs[tok] = 0.0
        else:
            probs[tok] = math.exp(lp) if lp < 0.0 else 1.0
    total = sum(probs.values())
    if total > 1.0:
        scale = 1.0 / total
        probs = {tok: p * scale for tok, p in probs.items()}
    return probs


def compute_coarse_kl_lower_bound(
    ref_top: Mapping[str, float],
    cand_top: Mapping[str, float],
    eps: float = 1e-12,
) -> tuple[float, float, int]:
    """Compute a DPI-valid coarse-KL lower bound, L_inf over shared support, and support size.

    This is a Data Processing Inequality (DPI) lower bound on the full-vocabulary KL
    divergence over the coarse partition ``{{t} : t in shared} U {V \\ shared}``,
    with residual tail masses ``p_tail`` and ``q_tail``. It is NOT an exact
    full-vocabulary KL divergence.
    """
    p_probs = _to_clamped_probs(ref_top)
    q_probs = _to_clamped_probs(cand_top)

    shared_tokens = set(ref_top.keys()) & set(cand_top.keys())
    shared_support_size = len(shared_tokens)

    linf_shared = 0.0
    for tok in shared_tokens:
        diff = abs(ref_top[tok] - cand_top[tok])
        if diff > linf_shared:
            linf_shared = diff

    # Residual tail masses outside each top-k support, plus unshared top-k mass
    # combined into the single coarse complement bucket V \ shared.
    p_shared_sum = sum(p_probs[tok] for tok in shared_tokens)
    q_shared_sum = sum(q_probs[tok] for tok in shared_tokens)
    p_tail = max(0.0, 1.0 - sum(p_probs.values()))
    q_tail = max(0.0, 1.0 - sum(q_probs.values()))
    p_other = max(0.0, p_tail + sum(p_probs[t] for t in p_probs if t not in shared_tokens))
    q_other = max(0.0, q_tail + sum(q_probs[t] for t in q_probs if t not in shared_tokens))

    # Keep partition sums consistent with 1.0 - shared_sum when FP rounding occurs.
    if abs((p_shared_sum + p_other) - 1.0) > 1e-12:
        p_other = max(0.0, 1.0 - p_shared_sum)
    if abs((q_shared_sum + q_other) - 1.0) > 1e-12:
        q_other = max(0.0, 1.0 - q_shared_sum)

    kl = 0.0
    for tok in shared_tokens:
        p_val = p_probs[tok]
        if p_val > 0.0:
            q_safe = max(q_probs[tok], eps)
            kl += p_val * math.log(p_val / q_safe)

    if p_other > 0.0:
        q_other_safe = max(q_other, eps)
        kl += p_other * math.log(p_other / q_other_safe)

    if kl < 0.0 or (kl < 1e-15 and linf_shared == 0.0 and ref_top == cand_top):
        kl = 0.0

    return (kl, linf_shared, shared_support_size)


def _has_nan_or_inf(step: TokenLogprobStep) -> bool:
    if math.isnan(step.logprob) or math.isinf(step.logprob):
        return True
    return any(math.isnan(v) or math.isinf(v) for v in step.top_logprobs.values())


def _top1_and_margin(step: TokenLogprobStep) -> tuple[str, float]:
    """Return (top1_token, p_ref(top1) - p_ref(top2)) from a step's top_logprobs."""
    if not step.top_logprobs:
        return (step.token, 0.0)
    probs = _to_clamped_probs(step.top_logprobs)
    ranked = sorted(probs.items(), key=lambda item: item[1], reverse=True)
    top1_tok, p1 = ranked[0]
    p2 = ranked[1][1] if len(ranked) >= 2 else 0.0
    return (top1_tok, max(0.0, p1 - p2))


def _select_primary_bug(detected: Sequence[BugClass]) -> BugClass | None:
    priority = (
        BugClass.NAN_OR_INF_LOGPROB,
        BugClass.HIGH_MARGIN_ARGMAX_FLIP,
        BugClass.COARSE_KL_DRIFT,
        BugClass.LINF_LOGPROB_DRIFT,
    )
    for bug in priority:
        if bug in detected:
            return bug
    return detected[0] if detected else None


def compare_steps(
    ref_steps: Sequence[TokenLogprobStep],
    cand_steps: Sequence[TokenLogprobStep],
    thresholds: OracleThresholds,
    mode: TeacherForcingMode,
    is_decode_check: bool = False,
) -> DifferentialOutcome:
    """Compare reference and candidate TokenLogprobStep sequences.

    For ``CHECKPOINT_PREFIX`` or ``is_decode_check=True``, stops accumulating
    divergence metrics immediately at ``first_divergent_pos`` where
    ``cand.token != ref.token``.
    """
    detected: list[BugClass] = []
    position_diffs: list[PositionDiff] = []
    first_divergent_pos: int | None = None
    max_kl = 0.0
    max_linf = 0.0
    margin_at_flip: float | None = None

    stop_on_divergence = mode == TeacherForcingMode.CHECKPOINT_PREFIX or is_decode_check

    for ref_step, cand_step in zip(ref_steps, cand_steps, strict=False):
        if _has_nan_or_inf(cand_step) or _has_nan_or_inf(ref_step):
            if BugClass.NAN_OR_INF_LOGPROB not in detected:
                detected.append(BugClass.NAN_OR_INF_LOGPROB)
            if cand_step.token != ref_step.token and first_divergent_pos is None:
                first_divergent_pos = ref_step.position
            if stop_on_divergence and cand_step.token != ref_step.token:
                break
            continue

        kl_lb, linf_shared, shared_size = compute_coarse_kl_lower_bound(
            ref_step.top_logprobs,
            cand_step.top_logprobs,
        )
        ref_top1, margin = _top1_and_margin(ref_step)
        cand_top1, _ = _top1_and_margin(cand_step)

        if kl_lb > max_kl:
            max_kl = kl_lb
        if linf_shared > max_linf:
            max_linf = linf_shared

        position_diffs.append(
            PositionDiff(
                position=ref_step.position,
                ref_token=ref_step.token,
                cand_token=cand_step.token,
                coarse_kl_lower_bound=kl_lb,
                linf_shared=linf_shared,
                margin_at_pos=margin,
                shared_support_size=shared_size,
                is_prompt_token=ref_step.is_prompt_token,
            )
        )

        if kl_lb > thresholds.threshold_kl and BugClass.COARSE_KL_DRIFT not in detected:
            detected.append(BugClass.COARSE_KL_DRIFT)
        if linf_shared > thresholds.threshold_linf and BugClass.LINF_LOGPROB_DRIFT not in detected:
            detected.append(BugClass.LINF_LOGPROB_DRIFT)

        if cand_top1 != ref_top1 and margin >= thresholds.margin_flip_min:
            if BugClass.HIGH_MARGIN_ARGMAX_FLIP not in detected:
                detected.append(BugClass.HIGH_MARGIN_ARGMAX_FLIP)
            if margin_at_flip is None:
                margin_at_flip = margin

        if cand_step.token != ref_step.token and first_divergent_pos is None:
            first_divergent_pos = ref_step.position

        if stop_on_divergence and cand_step.token != ref_step.token:
            break

    return DifferentialOutcome(
        bug_class=_select_primary_bug(detected),
        detected_bugs=detected,
        first_divergent_pos=first_divergent_pos,
        max_coarse_kl_lower_bound=max_kl,
        max_linf_error=max_linf,
        margin_at_flip=margin_at_flip,
        position_diffs=position_diffs,
        diagnostics={
            "mode": str(mode),
            "is_decode_check": is_decode_check,
            "compared_positions": len(position_diffs),
        },
    )
