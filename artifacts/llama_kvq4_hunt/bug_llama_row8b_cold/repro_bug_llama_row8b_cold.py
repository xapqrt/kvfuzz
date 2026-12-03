#!/usr/bin/env python3
"""Standalone zero-dependency reproducer for bug_llama_row8b_cold (linf_logprob_drift).

Exits 1 when the bug reproduces, 0 when fixed.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import math
import sys
from typing import Any
from urllib.parse import urlparse

import httpx

BUG_ID = json.loads('"bug_llama_row8b_cold"')
BUG_CLASS = json.loads('"linf_logprob_drift"')
TIMING_CLASS = json.loads('"concurrent_race"')
VICTIM_OP_ID = json.loads('"op_000"')
TEACHER_FORCING_MODE = json.loads('"checkpoint_prefix"')
COLD_REPRO_RATE = json.loads('1.0')
THRESHOLDS = json.loads('{"threshold_kl": 0.05, "threshold_linf": 0.4, "margin_flip_min": 0.05, "canary_logprob_delta": 3.0}')
OPS = json.loads('[{"op_id": "op_000", "kind": "teacher_forced_check", "delay_ms": 0, "prompt": "s0000_968", "max_tokens": 1, "temperature": 0.0, "seed": 244, "top_logprobs": 5, "echo": true, "cancel_after_chunks": null, "cache_salt": null, "json_schema": null, "canary_token": null, "check_against_oracle": true}, {"op_id": "op_004", "kind": "teacher_forced_check", "delay_ms": 0, "prompt": "seedpfx000_968", "max_tokens": 1, "temperature": 0.0, "seed": 248, "top_logprobs": 5, "echo": true, "cancel_after_chunks": null, "cache_salt": null, "json_schema": null, "canary_token": null, "check_against_oracle": true}, {"op_id": "op_005", "kind": "decode_check", "delay_ms": 0, "prompt": "seedpfx000_968", "max_tokens": 4, "temperature": 0.0, "seed": 249, "top_logprobs": 5, "echo": false, "cancel_after_chunks": null, "cache_salt": null, "json_schema": null, "canary_token": null, "check_against_oracle": true}, {"op_id": "op_006", "kind": "teacher_forced_check", "delay_ms": 0, "prompt": "s6000_573", "max_tokens": 1, "temperature": 0.0, "seed": 250, "top_logprobs": 5, "echo": true, "cancel_after_chunks": null, "cache_salt": null, "json_schema": null, "canary_token": null, "check_against_oracle": true}]')
ORACLE_BASELINES = json.loads('{"op_000": [{"position": 0, "token": "0", "logprob": -1.7673773765563965, "top_logprobs": {"0": -1.7673773765563965, "6": -2.5761351585388184, "8": -2.64516019821167, "4": -2.72908353805542, "1": -2.754117488861084}, "is_prompt_token": true}], "op_004": [{"position": 0, "token": "0", "logprob": -2.466775417327881, "top_logprobs": {"0": -2.466775417327881, "9": -2.5628609657287598, "8": -2.5734784603118896, "_": -2.68180513381958, "5": -2.690598964691162}, "is_prompt_token": true}], "op_005": [{"position": 0, "token": "0", "logprob": -2.466775417327881, "top_logprobs": {"0": -2.466775417327881, "9": -2.5628609657287598, "8": -2.5734784603118896, "_": -2.68180513381958, "5": -2.690598964691162}, "is_prompt_token": false}, {"position": 1, "token": "0", "logprob": -1.7061864137649536, "top_logprobs": {"0": -1.7061864137649536, "1": -2.511167526245117, "\\n\\n": -2.835155725479126, "3": -2.881709337234497, "9": -2.8998844623565674}, "is_prompt_token": false}, {"position": 2, "token": "0", "logprob": -1.3493353128433228, "top_logprobs": {"0": -1.3493353128433228, "1": -2.4577414989471436, "\\n\\n": -2.658320188522339, "3": -2.9837043285369873, "9": -3.013538122177124}, "is_prompt_token": false}, {"position": 3, "token": "0", "logprob": -0.8784218430519104, "top_logprobs": {"0": -0.8784218430519104, "1": -2.3912572860717773, "\\n\\n": -2.990018844604492, "8": -3.0959606170654297, "9": -3.151865005493164}, "is_prompt_token": false}], "op_006": [{"position": 0, "token": "0", "logprob": -1.9942882061004639, "top_logprobs": {"0": -1.9942882061004639, "5": -2.525926351547241, "1": -2.644447088241577, "2": -2.682955503463745, "_": -2.7329461574554443}, "is_prompt_token": true}]}')


def _to_clamped_probs(top_logprobs: dict[str, float]) -> dict[str, float]:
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
    ref_top: dict[str, float],
    cand_top: dict[str, float],
    eps: float = 1e-12,
) -> tuple[float, float, int]:
    p_probs = _to_clamped_probs(ref_top)
    q_probs = _to_clamped_probs(cand_top)
    shared = set(ref_top.keys()) & set(cand_top.keys())
    linf_shared = max((abs(ref_top[t] - cand_top[t]) for t in shared), default=0.0)

    p_shared_sum = sum(p_probs[t] for t in shared)
    q_shared_sum = sum(q_probs[t] for t in shared)
    p_other = max(0.0, 1.0 - p_shared_sum)
    q_other = max(0.0, 1.0 - q_shared_sum)

    kl = 0.0
    for t in shared:
        p_val = p_probs[t]
        if p_val > 0.0:
            kl += p_val * math.log(p_val / max(q_probs[t], eps))
    if p_other > 0.0:
        kl += p_other * math.log(p_other / max(q_other, eps))
    if kl < 0.0 or (kl < 1e-15 and linf_shared == 0.0 and ref_top == cand_top):
        kl = 0.0
    return kl, linf_shared, len(shared)


def _top1_and_margin(top_logprobs: dict[str, float], fallback_tok: str) -> tuple[str, float]:
    if not top_logprobs:
        return fallback_tok, 0.0
    probs = _to_clamped_probs(top_logprobs)
    ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    p1 = ranked[0][1]
    p2 = ranked[1][1] if len(ranked) >= 2 else 0.0
    return ranked[0][0], max(0.0, p1 - p2)


def _parse_steps(payload: dict[str, Any], prompt_tokens: int) -> tuple[str, list[dict[str, Any]]]:
    choices = payload.get("choices") or []
    if not choices:
        return "", []
    choice = choices[0]
    text = str(choice.get("text") or "")
    lp = choice.get("logprobs") or {}
    content_list = lp.get("content")
    if isinstance(content_list, list) and content_list:
        steps: list[dict[str, Any]] = []
        for idx, entry in enumerate(content_list):
            if not isinstance(entry, dict):
                continue
            tok = str(entry.get("token") or "")
            raw_lp = entry.get("logprob")
            if raw_lp is None:
                continue
            lp_val = float(raw_lp)
            top_map: dict[str, float] = {}
            raw_top_list = entry.get("top_logprobs")
            if isinstance(raw_top_list, list):
                for cand in raw_top_list:
                    if isinstance(cand, dict):
                        c_tok = str(cand.get("token") or "")
                        c_lp = cand.get("logprob")
                        if c_lp is not None:
                            top_map[c_tok] = float(c_lp)
            if not top_map:
                top_map[tok] = lp_val
            steps.append(
                {
                    "position": idx,
                    "token": tok,
                    "logprob": lp_val,
                    "top_logprobs": top_map,
                    "is_prompt_token": idx < prompt_tokens,
                }
            )
        return text, steps

    tokens = lp.get("tokens") or []
    token_lps = lp.get("token_logprobs") or []
    top_lps = lp.get("top_logprobs") or []
    steps: list[dict[str, Any]] = []
    for pos, tok in enumerate(tokens):
        raw_lp = token_lps[pos] if pos < len(token_lps) else None
        if raw_lp is None:
            continue
        lp_val = float(raw_lp)
        raw_top = top_lps[pos] if pos < len(top_lps) and isinstance(top_lps[pos], dict) else {}
        top_map = {str(k): float(v) for k, v in raw_top.items() if v is not None}
        if not top_map:
            top_map[str(tok)] = lp_val
        steps.append(
            {
                "position": pos,
                "token": str(tok),
                "logprob": lp_val,
                "top_logprobs": top_map,
                "is_prompt_token": pos < prompt_tokens,
            }
        )
    return text, steps


async def _raw_sse_abort(base_url: str, op: dict[str, Any]) -> dict[str, Any]:
    parsed = urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = f"{parsed.path.rstrip('/')}/v1/completions"
    payload = json.dumps(
        {
            "prompt": op["prompt"],
            "max_tokens": op["max_tokens"],
            "temperature": op["temperature"],
            "seed": op["seed"],
            "stream": True,
            "echo": op["echo"],
            "logprobs": op["top_logprobs"],
        }
    ).encode("utf-8")
    req = (
        f"POST {path} HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        "Content-Type: application/json\r\n"
        "Accept: text/event-stream\r\n"
        f"Content-Length: {len(payload)}\r\n"
        "Connection: close\r\n\r\n"
    ).encode("ascii") + payload
    reader, writer = await asyncio.open_connection(host, port)
    chunks = 0
    limit = int(op.get("cancel_after_chunks") or 1)
    try:
        writer.write(req)
        await writer.drain()
        while chunks < limit:
            line = await asyncio.wait_for(reader.readline(), timeout=15.0)
            if not line:
                break
            if line.startswith(b"data:"):
                chunks += 1
        writer.transport.abort()
        return {
            "op_id": op["op_id"],
            "success": True,
            "http_status": 200,
            "text": "",
            "steps": [],
        }
    except Exception as exc:  # noqa: BLE001
        writer.transport.abort()
        return {
            "op_id": op["op_id"],
            "success": False,
            "error": str(exc),
            "text": "",
            "steps": [],
        }


async def _execute_op(
    client: httpx.AsyncClient,
    base_url: str,
    op: dict[str, Any],
) -> dict[str, Any]:
    if op["kind"] == "stream_cancel" or op.get("cancel_after_chunks") is not None:
        return await _raw_sse_abort(base_url, op)

    body: dict[str, Any] = {
        "prompt": op["prompt"],
        "max_tokens": op["max_tokens"],
        "temperature": op["temperature"],
        "seed": op["seed"],
        "echo": op["echo"],
        "logprobs": op["top_logprobs"],
    }
    if op.get("cache_salt") is not None:
        body["cache_salt"] = op["cache_salt"]
    if op.get("json_schema") is not None:
        body["response_format"] = {"type": "json_schema", "json_schema": op["json_schema"]}

    try:
        resp = await client.post(
            f"{base_url.rstrip('/')}/v1/completions",
            json=body,
            timeout=30.0,
        )
        if resp.status_code >= 500:
            return {
                "op_id": op["op_id"],
                "success": False,
                "http_status": resp.status_code,
                "error": resp.text,
                "text": "",
                "steps": [],
            }
        resp.raise_for_status()
        payload = resp.json()
        text, steps = _parse_steps(payload, len(op["prompt"].split()))
        return {
            "op_id": op["op_id"],
            "success": True,
            "http_status": resp.status_code,
            "text": text,
            "steps": steps,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "op_id": op["op_id"],
            "success": False,
            "error": str(exc),
            "text": "",
            "steps": [],
        }


async def run_repro(base_url: str, reset: bool = True) -> int:
    async with httpx.AsyncClient() as client:
        if reset:
            with contextlib.suppress(httpx.HTTPError):
                await client.post(f"{base_url.rstrip('/')}/reset", timeout=5.0)

        results: list[dict[str, Any] | None] = [None] * len(OPS)
        if TIMING_CLASS == "sequential_state_bug":
            for idx, op in enumerate(OPS):
                results[idx] = await _execute_op(client, base_url, op)
        else:
            zero_indices = [i for i, op in enumerate(OPS) if op.get("delay_ms", 0) == 0]
            barrier = asyncio.Barrier(len(zero_indices)) if len(zero_indices) >= 2 else None

            async def _run_one(idx: int, op: dict[str, Any]) -> None:
                delay = int(op.get("delay_ms", 0))
                if delay > 0:
                    await asyncio.sleep(delay / 1000.0)
                if barrier is not None and idx in zero_indices:
                    with contextlib.suppress(asyncio.BrokenBarrierError, TimeoutError):
                        await asyncio.wait_for(barrier.wait(), timeout=5.0)
                results[idx] = await _execute_op(client, base_url, op)

            await asyncio.gather(*(_run_one(i, op) for i, op in enumerate(OPS)))

    res_by_id = {r["op_id"]: r for r in results if r is not None}
    reproduced = False
    diff_rows: list[tuple[str, int, str, str, float, float]] = []

    for op in OPS:
        op_id = op["op_id"]
        res = res_by_id.get(op_id)
        if res is None:
            continue

        if not res["success"] and op["kind"] != "stream_cancel":
            if BUG_CLASS in ("server_crash", "server_hang", "http_5xx_error"):
                reproduced = True

        if op.get("json_schema") is not None and res["success"]:
            try:
                parsed = json.loads(res["text"].strip())
                req_keys = op["json_schema"].get("required") or []
                if isinstance(req_keys, list) and (
                    not isinstance(parsed, dict) or not all(k in parsed for k in req_keys)
                ):
                    reproduced = True
            except json.JSONDecodeError:
                reproduced = True

        if op["kind"] == "canary_probe" and op.get("canary_token") and res["success"]:
            tok = str(op["canary_token"])
            if tok in res["text"]:
                reproduced = True
            for step in res["steps"]:
                top_lp = step["top_logprobs"]
                if (
                    tok in top_lp
                    and top_lp[tok] - (-20.0) > THRESHOLDS["canary_logprob_delta"]
                ):
                    reproduced = True

        ref_steps = ORACLE_BASELINES.get(op_id, [])
        if not ref_steps:
            for cand_s in res["steps"]:
                if math.isnan(cand_s["logprob"]) or math.isinf(cand_s["logprob"]) or any(
                    math.isnan(v) or math.isinf(v) for v in cand_s["top_logprobs"].values()
                ):
                    reproduced = True
                    diff_rows.append(
                        (
                            op_id,
                            cand_s["position"],
                            "<none>",
                            cand_s["token"],
                            float("nan"),
                            float("nan"),
                        )
                    )
        for ref_s, cand_s in zip(ref_steps, res["steps"], strict=False):
            if math.isnan(cand_s["logprob"]) or math.isinf(cand_s["logprob"]) or any(
                math.isnan(v) or math.isinf(v) for v in cand_s["top_logprobs"].values()
            ):
                reproduced = True
                diff_rows.append(
                    (
                        op_id,
                        ref_s["position"],
                        ref_s["token"],
                        cand_s["token"],
                        float("nan"),
                        float("nan"),
                    )
                )
                continue
            kl, linf, _ = compute_coarse_kl_lower_bound(
                ref_s["top_logprobs"],
                cand_s["top_logprobs"],
            )
            ref_top1, margin = _top1_and_margin(ref_s["top_logprobs"], ref_s["token"])
            cand_top1, _ = _top1_and_margin(cand_s["top_logprobs"], cand_s["token"])
            diff_rows.append((op_id, ref_s["position"], ref_top1, cand_top1, kl, linf))
            if kl > THRESHOLDS["threshold_kl"] or linf > THRESHOLDS["threshold_linf"]:
                reproduced = True
            if cand_top1 != ref_top1 and margin >= THRESHOLDS["margin_flip_min"]:
                reproduced = True

    print(
        f"Bug: {BUG_ID} | Class: {BUG_CLASS} | Timing: {TIMING_CLASS} | "
        f"Cold Repro Rate: {COLD_REPRO_RATE:.0%}"
    )
    header = (
        f"{'op_id':<16} {'pos':>4} {'ref':<12} {'cand':<12} "
        f"{'coarse_kl_lower_bound':>22} {'linf_shared':>12}"
    )
    print(header)
    print("-" * 82)
    for op_id, pos, ref_t, cand_t, kl, linf in diff_rows:
        print(
            f"{op_id:<16} {pos:>4} {ref_t:<12} {cand_t:<12} "
            f"{kl:>22.6f} {linf:>12.6f}"
        )

    print(f"\nSTATUS: {'REPRODUCED' if reproduced else 'FIXED'}")
    return 1 if reproduced else 0


def main() -> None:
    parser = argparse.ArgumentParser(description=f"Reproduce {BUG_ID} ({BUG_CLASS})")
    parser.add_argument(
        "--base-url",
        default='http://127.0.0.1:18011',
        help="Target server base URL",
    )
    parser.add_argument("--no-reset", action="store_true", help="Skip POST /reset before running")
    args = parser.parse_args()
    sys.exit(asyncio.run(run_repro(args.base_url, reset=not args.no_reset)))


if __name__ == "__main__":
    main()
