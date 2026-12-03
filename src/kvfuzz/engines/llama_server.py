"""llama.cpp llama-server adapter with /v1/completions and /completion n_probs normalizer."""

from __future__ import annotations

import time
from typing import Any

import httpx

from kvfuzz.config import EngineProfileConfig, WatchdogConfig
from kvfuzz.engines.base import EngineAdapter, parse_openai_completions_steps
from kvfuzz.schemas import (
    EngineCapabilities,
    EngineKind,
    EngineMode,
    OpExecutionResult,
    ScheduledOp,
    TeacherForcingMode,
    TokenLogprobStep,
)


def parse_llama_completion_steps(
    payload: dict[str, Any],
) -> tuple[str, list[TokenLogprobStep]]:
    """Normalize llama.cpp /completion (n_probs) JSON response into (text, steps)."""
    text = str(payload.get("content") or "")
    probs = payload.get("completion_probabilities")
    if not isinstance(probs, list):
        return text, []

    steps: list[TokenLogprobStep] = []
    for idx, entry in enumerate(probs):
        if not isinstance(entry, dict):
            continue
        tok = str(entry.get("token") or entry.get("content") or "")
        raw_lp = entry.get("logprob")
        top_list = entry.get("top_logprobs") or entry.get("probs") or []

        top_map: dict[str, float] = {}
        if isinstance(top_list, list):
            for cand in top_list:
                if isinstance(cand, dict):
                    c_tok = str(cand.get("token") or cand.get("tok_str") or "")
                    c_lp = cand.get("logprob")
                    if c_lp is not None:
                        top_map[c_tok] = float(c_lp)

        if raw_lp is not None:
            lp_val = float(raw_lp)
        elif tok in top_map:
            lp_val = top_map[tok]
        elif top_map:
            lp_val = max(top_map.values())
        else:
            continue

        if not top_map:
            top_map[tok] = lp_val

        steps.append(
            TokenLogprobStep(
                position=idx,
                token=tok,
                logprob=lp_val,
                top_logprobs=top_map,
                is_prompt_token=False,
            )
        )

    return text, steps


class LlamaServerAdapter(EngineAdapter):
    """Adapter for llama.cpp llama-server."""

    kind = EngineKind.LLAMA_SERVER

    def __init__(
        self,
        config: EngineProfileConfig,
        watchdog_config: WatchdogConfig | None = None,
    ) -> None:
        super().__init__(config, watchdog_config)
        self.engine_version = "llama-server"

    def build_launch_command(self, mode: EngineMode) -> list[str]:
        port = self.config.oracle_port if mode == EngineMode.ORACLE else self.config.stress_port
        cmd = (
            list(self.config.command)
            if self.config.command
            else ["llama-server", "-m", self.config.model]
        )
        cmd.extend(
            [
                "--host",
                self.config.host,
                "--port",
                str(port),
                "-c",
                str(self.config.max_model_len),
                "--metrics",
            ]
        )
        if mode == EngineMode.ORACLE:
            cmd.extend(
                ["--parallel", "1", "--no-cont-batching", "--no-cache-prompt", "--cache-ram", "0"]
            )
        else:
            cmd.extend(
                ["--parallel", "4", "--cont-batching", "--cache-prompt", "--cache-reuse", "16"]
            )
        cmd.extend(self.config.extra_args)
        return cmd

    async def reset_kv_state(self, *, hard: bool = False) -> None:
        """Always restart llama-server; /slots/{id}?action=erase does not clear KV/--cache-ram."""
        await self.restart(self._mode)

    async def probe_capabilities(self) -> EngineCapabilities:
        supports_metrics = False
        supports_echo = False
        try:
            async with httpx.AsyncClient() as client:
                met_resp = await client.get(f"{self.base_url}/metrics", timeout=2.0)
                supports_metrics = met_resp.status_code == 200
                probe_resp = await client.post(
                    f"{self.base_url}/v1/completions",
                    json={
                        "model": self.config.model,
                        "prompt": "Hello world probe",
                        "max_tokens": 1,
                        "temperature": 0.0,
                        "seed": 42,
                        "logprobs": 5,
                        "echo": True,
                        "stream": False,
                    },
                    timeout=5.0,
                )
                if probe_resp.status_code == 200:
                    _, steps = parse_openai_completions_steps(
                        probe_resp.json(),
                        prompt_token_count=3,
                    )
                    supports_echo = len(steps) > 1
        except httpx.HTTPError:
            pass

        return EngineCapabilities(
            supports_echo_logprobs=supports_echo,
            supports_cache_salt=False,
            supports_json_schema=True,
            supports_metrics_endpoint=supports_metrics,
            teacher_forcing_mode=(
                TeacherForcingMode.NATIVE_ECHO
                if supports_echo
                else TeacherForcingMode.CHECKPOINT_PREFIX
            ),
        )

    def _build_completions_payload(self, op: ScheduledOp, stream: bool) -> dict[str, Any]:
        payload = super()._build_completions_payload(op, stream=stream)
        # llama-server does not support cache_salt
        payload.pop("cache_salt", None)
        # llama-server /v1/completions expects top-level json_schema, not response_format
        if op.json_schema is not None:
            payload.pop("response_format", None)
            payload["json_schema"] = op.json_schema
        return payload

    async def execute_native_completion(
        self,
        op: ScheduledOp,
        client: httpx.AsyncClient,
    ) -> OpExecutionResult:
        """Execute against llama.cpp native /completion endpoint with n_probs."""
        payload: dict[str, Any] = {
            "prompt": op.prompt,
            "n_predict": op.max_tokens,
            "temperature": op.temperature,
            "seed": op.seed,
            "n_probs": op.top_logprobs,
            "stream": False,
        }
        if op.json_schema is not None:
            payload["json_schema"] = op.json_schema

        start_ts = time.perf_counter()
        try:
            resp = await client.post(
                f"{self.base_url}/completion",
                json=payload,
                timeout=self.watchdog_config.request_timeout_s,
            )
            latency_ms = (time.perf_counter() - start_ts) * 1000.0
            if resp.status_code != 200:
                return OpExecutionResult(
                    op_id=op.op_id,
                    kind=op.kind,
                    success=False,
                    http_status=resp.status_code,
                    error=f"HTTP {resp.status_code}: {resp.text[:200]}",
                    latency_ms=latency_ms,
                )
            data: dict[str, Any] = resp.json()
            if "completion_probabilities" in data:
                text, steps = parse_llama_completion_steps(data)
            else:
                text, steps = parse_openai_completions_steps(data, prompt_token_count=0)
            return OpExecutionResult(
                op_id=op.op_id,
                kind=op.kind,
                success=True,
                http_status=resp.status_code,
                steps=steps,
                text=text,
                latency_ms=latency_ms,
            )
        except httpx.HTTPError as exc:
            return OpExecutionResult(
                op_id=op.op_id,
                kind=op.kind,
                success=False,
                error=f"HTTP error: {exc}",
                latency_ms=(time.perf_counter() - start_ts) * 1000.0,
            )
