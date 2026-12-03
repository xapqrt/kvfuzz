"""Deterministic mock_buggy FastAPI server with 5 toggleable KV-cache bug modes."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, Request, Response
from fastapi.responses import PlainTextResponse, StreamingResponse

from kvfuzz.config import EngineProfileConfig, WatchdogConfig
from kvfuzz.engines.base import EngineAdapter
from kvfuzz.schemas import (
    EngineCapabilities,
    EngineKind,
    EngineMode,
    TeacherForcingMode,
)

ALL_BUG_MODES: tuple[str, ...] = (
    "block_boundary_corrupt",
    "cancel_nan_poison",
    "canary_bleed",
    "batch_overlap_race",
    "grammar_desync",
)


@dataclass
class MockServerState:
    """Mutable state for the deterministic mock_buggy server."""

    mode: EngineMode = EngineMode.STRESS
    bug_modes: dict[str, bool] = field(
        default_factory=lambda: {name: True for name in ALL_BUG_MODES}
    )
    block_size: int = 16
    num_cache_slots: int = 4

    # Prefix cache: namespace (cache_salt or "") -> list of cached token lists
    prefix_cache: dict[str, list[list[str]]] = field(default_factory=dict)

    # Fixed-size KV cache slots for canary_bleed
    cache_slots: list[str | None] = field(default_factory=lambda: [None, None, None, None])
    slot_cursor: int = 0

    # Cancel -> NaN poison flag
    nan_poison_armed: bool = False

    # Concurrency tracking
    in_flight: int = 0
    in_flight_unconstrained: int = 0

    # Prometheus metrics
    requests_total: int = 0
    prefix_cache_hits_total: int = 0
    evictions_total: int = 0
    preemptions_total: int = 0

    def reset(self) -> None:
        """Reset all mutable KV-cache and race-tracking state."""
        self.prefix_cache.clear()
        self.cache_slots = [None] * self.num_cache_slots
        self.slot_cursor = 0
        self.nan_poison_armed = False
        self.in_flight = 0
        self.in_flight_unconstrained = 0
        self.requests_total = 0
        self.prefix_cache_hits_total = 0
        self.evictions_total = 0
        self.preemptions_total = 0

    def is_bug_active(self, name: str) -> bool:
        return self.mode == EngineMode.STRESS and self.bug_modes.get(name, False)


def _deterministic_candidates(context_key: str) -> tuple[list[str], list[float]]:
    """Return 5 deterministic candidate tokens and their logprobs for a context key."""
    digest = hashlib.sha256(context_key.encode("utf-8")).hexdigest()
    idx = int(digest[:8], 16) % 20
    vocab = [f"tok_{i}" for i in range(25)]
    cands = [vocab[(idx + offset) % len(vocab)] for offset in range(5)]
    # Sum of exp(lp) = 0.951 + 0.030 + 0.015 + 0.008 + 0.005 ~ 1.0
    lps = [-0.05, -3.50, -4.20, -4.80, -5.20]
    return cands, lps


def _extract_canary_token(tokens: list[str]) -> str | None:
    """Return a canary-like token from prompt tokens if present."""
    for tok in tokens:
        lower = tok.lower()
        if lower.startswith("canary_") or "canary" in lower:
            return tok
    return None


def create_mock_app(
    mode: EngineMode = EngineMode.STRESS,
    bug_modes: dict[str, bool] | None = None,
    block_size: int = 16,
    num_cache_slots: int = 4,
) -> FastAPI:
    """Create the deterministic FastAPI mock_buggy application."""
    app = FastAPI(title="kvfuzz-mock-buggy", version="0.1.0")
    initial_bugs = {name: True for name in ALL_BUG_MODES}
    if bug_modes is not None:
        initial_bugs.update(bug_modes)

    state = MockServerState(
        mode=mode,
        bug_modes=initial_bugs,
        block_size=block_size,
        num_cache_slots=num_cache_slots,
        cache_slots=[None] * num_cache_slots,
    )
    app.state.mock_state = state

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "mode": state.mode.value,
            "bug_modes": dict(state.bug_modes),
        }

    @app.get("/metrics", response_class=PlainTextResponse)
    async def metrics() -> str:
        lines = [
            "# HELP kvfuzz_requests_total Total completions requests",
            "# TYPE kvfuzz_requests_total counter",
            f"kvfuzz_requests_total {state.requests_total}",
            "# HELP kvfuzz_prefix_cache_hits_total Prefix cache hits",
            "# TYPE kvfuzz_prefix_cache_hits_total counter",
            f"kvfuzz_prefix_cache_hits_total {state.prefix_cache_hits_total}",
            "# HELP kvfuzz_evictions_total KV cache slot evictions",
            "# TYPE kvfuzz_evictions_total counter",
            f"kvfuzz_evictions_total {state.evictions_total}",
            "# HELP kvfuzz_preemptions_total Request preemptions",
            "# TYPE kvfuzz_preemptions_total counter",
            f"kvfuzz_preemptions_total {state.preemptions_total}",
            "# HELP kvfuzz_in_flight_requests Currently in-flight requests",
            "# TYPE kvfuzz_in_flight_requests gauge",
            f"kvfuzz_in_flight_requests {state.in_flight}",
        ]
        return "\n".join(lines) + "\n"

    @app.post("/reset")
    async def reset() -> dict[str, str]:
        state.reset()
        return {"status": "reset"}

    @app.post("/config")
    async def configure(body: dict[str, Any]) -> dict[str, Any]:
        if "mode" in body:
            state.mode = EngineMode(str(body["mode"]))
        if "bug_modes" in body and isinstance(body["bug_modes"], dict):
            for k, v in body["bug_modes"].items():
                if k in state.bug_modes:
                    state.bug_modes[k] = bool(v)
        return {
            "mode": state.mode.value,
            "bug_modes": dict(state.bug_modes),
        }

    @app.post("/v1/completions")
    async def completions(request: Request) -> Response:
        body: dict[str, Any] = await request.json()
        prompt = str(body.get("prompt") or "")
        max_tokens = int(body.get("max_tokens", 1))
        seed = int(body.get("seed", 42))
        echo = bool(body.get("echo", False))
        stream = bool(body.get("stream", False))
        cache_salt = str(body.get("cache_salt") or "")
        response_format = body.get("response_format")
        has_schema = response_format is not None

        prompt_tokens = prompt.split()
        state.requests_total += 1

        # Track concurrency & unconstrained overlap
        state.in_flight += 1
        if not has_schema:
            state.in_flight_unconstrained += 1

        try:
            overlapped = state.in_flight >= 2
            grammar_overlap = has_schema and state.in_flight_unconstrained > 0

            # Small yield so simultaneously launched requests overlap reliably
            if not stream:
                await asyncio.sleep(0.025)
                overlapped = overlapped or (state.in_flight >= 2)
                grammar_overlap = grammar_overlap or (
                    has_schema and state.in_flight_unconstrained > 0
                )

            # Check prefix cache for block_boundary_corrupt & metrics
            ns_entries = state.prefix_cache.setdefault(cache_salt, [])
            prefix_hit = False
            boundary_corrupt = False
            if len(prompt_tokens) >= state.block_size:
                prefix = prompt_tokens[: state.block_size]
                for prev in ns_entries:
                    if len(prev) >= state.block_size and prev[: state.block_size] == prefix:
                        prefix_hit = True
                        if (
                            len(prompt_tokens) > state.block_size
                            and prev[state.block_size :] != prompt_tokens[state.block_size :]
                        ):
                            boundary_corrupt = True
                        break
            if prefix_hit:
                state.prefix_cache_hits_total += 1
            ns_entries.append(prompt_tokens)

            # Check KV cache slot wrap-around for canary_bleed
            slot = state.slot_cursor % state.num_cache_slots
            state.slot_cursor += 1
            evicted_canary = state.cache_slots[slot]
            wrapped = state.slot_cursor > state.num_cache_slots
            if wrapped:
                state.evictions_total += 1
            state.cache_slots[slot] = _extract_canary_token(prompt_tokens)

            leaked_canary: str | None = None
            if (
                state.is_bug_active("canary_bleed")
                and wrapped
                and evicted_canary is not None
                and not echo
                and max_tokens >= 1
            ):
                leaked_canary = evicted_canary

            # Consume cancel_nan_poison if armed
            inject_nan = False
            if state.is_bug_active("cancel_nan_poison") and state.nan_poison_armed:
                state.nan_poison_armed = False
                inject_nan = True

            if stream:
                return StreamingResponse(
                    _stream_sse(
                        request=request,
                        state=state,
                        prompt=prompt,
                        max_tokens=max(1, max_tokens),
                        seed=seed,
                        inject_nan=inject_nan,
                    ),
                    media_type="text/event-stream",
                )

            # Build non-streaming response
            tokens_out: list[str] = []
            token_lps_out: list[float] = []
            top_lps_out: list[dict[str, float]] = []

            if echo:
                for pos, p_tok in enumerate(prompt_tokens):
                    cands, lps = _deterministic_candidates(f"{prompt}:p:{pos}:{seed}")
                    top_map = {p_tok: lps[0]}
                    for c_tok, c_lp in zip(cands[1:], lps[1:], strict=True):
                        top_map[c_tok] = c_lp
                    lp_val = lps[0]

                    if (
                        pos == state.block_size
                        and boundary_corrupt
                        and state.is_bug_active("block_boundary_corrupt")
                    ):
                        lp_val = lp_val + 1.8
                        top_map[p_tok] = lp_val

                    if inject_nan and pos == 0:
                        lp_val = float("nan")
                        top_map[p_tok] = float("nan")

                    tokens_out.append(p_tok)
                    token_lps_out.append(lp_val)
                    top_lps_out.append(top_map)

            # Generated tokens
            gen_parts: list[str] = []
            if has_schema and max_tokens >= 1:
                if grammar_overlap and state.is_bug_active("grammar_desync"):
                    gen_text = "{invalid_json: true, missing_quote"
                else:
                    gen_text = '{"status": "ok", "valid": true}'
                cands, lps = _deterministic_candidates(f"{prompt}:g:0:{seed}")
                top_map = dict(zip(cands, lps, strict=True))
                tokens_out.append(gen_text)
                token_lps_out.append(lps[0])
                top_lps_out.append(top_map)
                gen_parts.append(gen_text)
            else:
                for g_idx in range(max_tokens):
                    cands, lps = _deterministic_candidates(f"{prompt}:g:{g_idx}:{seed}")
                    top_map = dict(zip(cands, lps, strict=True))
                    chosen_tok = cands[0]
                    chosen_lp = lps[0]

                    if g_idx == 0 and leaked_canary is not None:
                        chosen_tok = leaked_canary
                        chosen_lp = -0.02
                        top_map = {
                            leaked_canary: -0.02,
                            cands[0]: -4.50,
                            cands[1]: -5.00,
                            cands[2]: -5.40,
                            cands[3]: -5.80,
                        }
                    elif g_idx == 0 and overlapped and state.is_bug_active("batch_overlap_race"):
                        # High-margin argmax flip + coarse_kl > 0.4
                        chosen_tok = cands[1]
                        chosen_lp = lps[0]
                        top_map[cands[1]] = lps[0]
                        top_map[cands[0]] = lps[1]

                    if inject_nan and not echo and g_idx == 0:
                        chosen_lp = float("nan")
                        top_map[chosen_tok] = float("nan")

                    tokens_out.append(chosen_tok)
                    token_lps_out.append(chosen_lp)
                    top_lps_out.append(top_map)
                    gen_parts.append(chosen_tok)

            payload: dict[str, Any] = {
                "id": f"cmpl-mock-{state.requests_total}",
                "object": "text_completion",
                "model": "mock-tiny-lm",
                "choices": [
                    {
                        "index": 0,
                        "text": " ".join(gen_parts) if len(gen_parts) > 1 else "".join(gen_parts),
                        "finish_reason": "length",
                        "logprobs": {
                            "tokens": tokens_out,
                            "token_logprobs": token_lps_out,
                            "top_logprobs": top_lps_out,
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": len(prompt_tokens),
                    "completion_tokens": len(gen_parts),
                    "total_tokens": len(prompt_tokens) + len(gen_parts),
                },
            }
            return Response(
                content=json.dumps(payload, allow_nan=True),
                media_type="application/json",
            )
        finally:
            state.in_flight = max(0, state.in_flight - 1)
            if not has_schema:
                state.in_flight_unconstrained = max(0, state.in_flight_unconstrained - 1)

    return app


async def _stream_sse(
    request: Request,
    state: MockServerState,
    prompt: str,
    max_tokens: int,
    seed: int,
    inject_nan: bool,
) -> AsyncIterator[str]:
    """Stream SSE chunks and arm cancel_nan_poison if client aborts mid-stream."""
    completed = False
    try:
        for g_idx in range(max_tokens):
            if await request.is_disconnected():
                return
            cands, lps = _deterministic_candidates(f"{prompt}:g:{g_idx}:{seed}")
            top_map = dict(zip(cands, lps, strict=True))
            chosen_lp = float("nan") if (inject_nan and g_idx == 0) else lps[0]
            if inject_nan and g_idx == 0:
                top_map[cands[0]] = float("nan")

            chunk_payload = {
                "id": f"cmpl-mock-{state.requests_total}",
                "object": "text_completion",
                "choices": [
                    {
                        "index": 0,
                        "text": cands[0],
                        "finish_reason": None if g_idx < max_tokens - 1 else "length",
                        "logprobs": {
                            "tokens": [cands[0]],
                            "token_logprobs": [chosen_lp],
                            "top_logprobs": [top_map],
                        },
                    }
                ],
            }
            yield f"data: {json.dumps(chunk_payload, allow_nan=True)}\n\n"
            await asyncio.sleep(0.02)
            if await request.is_disconnected():
                return
        yield "data: [DONE]\n\n"
        completed = True
    except asyncio.CancelledError:
        return
    finally:
        if not completed:
            state.nan_poison_armed = True


class MockServerManager:
    """Convenience manager for starting, configuring, resetting, and stopping mock_buggy."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 18101,
        mode: EngineMode = EngineMode.STRESS,
        block_size: int = 16,
    ) -> None:
        self.adapter = MockBuggyAdapter(
            EngineProfileConfig(
                kind=EngineKind.MOCK_BUGGY,
                model="mock-tiny-lm",
                host=host,
                oracle_port=port,
                stress_port=port,
                block_size=block_size,
                startup_timeout_s=15.0,
            ),
            WatchdogConfig(),
        )
        self._initial_mode = mode

    @property
    def base_url(self) -> str:
        return self.adapter.base_url

    async def start(self, mode: EngineMode | None = None) -> None:
        await self.adapter.start(mode or self._initial_mode)

    async def stop(self) -> None:
        await self.adapter.stop()

    async def reset(self) -> None:
        await self.adapter.reset_state()

    async def set_bug_modes(
        self,
        bug_modes: dict[str, bool],
        mode: EngineMode | None = None,
    ) -> None:
        await self.adapter.set_bug_modes(bug_modes, mode=mode)


class MockBuggyAdapter(EngineAdapter):
    """EngineAdapter for the deterministic mock_buggy FastAPI server."""

    kind = EngineKind.MOCK_BUGGY

    def __init__(
        self,
        config: EngineProfileConfig,
        watchdog_config: WatchdogConfig | None = None,
    ) -> None:
        super().__init__(config, watchdog_config)
        self.engine_version = "0.1.0-mock"

    def build_launch_command(self, mode: EngineMode) -> list[str]:
        if self.config.command:
            return list(self.config.command)
        return [
            sys.executable,
            "-m",
            "kvfuzz.engines.mock_buggy",
            "--host",
            self.config.host,
            "--port",
            str(self.port),
            "--mode",
            mode.value,
            "--block-size",
            str(self.config.block_size),
            *self.config.extra_args,
        ]

    async def probe_capabilities(self) -> EngineCapabilities:
        return EngineCapabilities(
            supports_echo_logprobs=True,
            supports_cache_salt=True,
            supports_json_schema=True,
            supports_metrics_endpoint=True,
            teacher_forcing_mode=TeacherForcingMode.NATIVE_ECHO,
        )

    async def reset_kv_state(self, *, hard: bool = False) -> None:
        """Reset mock_buggy state via POST /reset, or restart when hard=True or on failure."""
        if not hard:
            try:
                async with httpx.AsyncClient() as client:
                    resp = await client.post(
                        f"{self.base_url}/reset",
                        timeout=self.watchdog_config.health_timeout_s,
                    )
                    if resp.status_code == 200:
                        return
            except httpx.HTTPError:
                pass
        await self.restart(self._mode)

    async def reset_state(self) -> None:
        """Reset mock_buggy state via reset_kv_state(hard=False)."""
        await self.reset_kv_state(hard=False)

    async def set_bug_modes(
        self,
        bug_modes: dict[str, bool],
        mode: EngineMode | None = None,
    ) -> None:
        """Dynamically enable/disable bug modes on a running mock_buggy server."""
        payload: dict[str, Any] = {"bug_modes": bug_modes}
        if mode is not None:
            payload["mode"] = mode.value
            self._mode = mode
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                f"{self.base_url}/config",
                json=payload,
                timeout=self.watchdog_config.health_timeout_s,
            )
            resp.raise_for_status()


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint to run the mock_buggy FastAPI server."""
    parser = argparse.ArgumentParser(description="Run kvfuzz mock_buggy server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18101)
    parser.add_argument("--mode", choices=["oracle", "stress"], default="stress")
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--cache-slots", type=int, default=4)
    args = parser.parse_args(argv)

    app = create_mock_app(
        mode=EngineMode(args.mode),
        block_size=args.block_size,
        num_cache_slots=args.cache_slots,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
