"""Base engine adapter interface, process watchdog, and response/metrics parsers."""

from __future__ import annotations

import asyncio
import atexit
import contextlib
import json
import os
import re
import signal
import subprocess
import time
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
import psutil  # type: ignore[import-untyped]

from kvfuzz.config import EngineProfileConfig, KvfuzzConfig, WatchdogConfig
from kvfuzz.schemas import (
    EngineCapabilities,
    EngineKind,
    EngineMode,
    OpExecutionResult,
    OpKind,
    ScheduledOp,
    TokenLogprobStep,
)

_ACTIVE_PIDS: set[int] = set()
_ATEXIT_REGISTERED = False

_PROM_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+([^\s]+)(?:\s+\d+)?$"
)


def kill_process_tree(pid: int) -> None:
    """Terminate and hard-kill a process and all its children."""
    try:
        parent = psutil.Process(pid)
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return

    children: list[psutil.Process] = []
    with contextlib.suppress(psutil.NoSuchProcess, psutil.AccessDenied):
        children = parent.children(recursive=True)

    for child in children:
        with contextlib.suppress(psutil.NoSuchProcess, psutil.AccessDenied):
            child.kill()

    try:
        parent.terminate()
        parent.wait(timeout=2.0)
    except psutil.TimeoutExpired:
        try:
            parent.kill()
            parent.wait(timeout=2.0)
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.TimeoutExpired):
            pass
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass


def _cleanup_active_pids() -> None:
    for pid in list(_ACTIVE_PIDS):
        kill_process_tree(pid)
        _ACTIVE_PIDS.discard(pid)


def _ensure_atexit_registered() -> None:
    global _ATEXIT_REGISTERED
    if not _ATEXIT_REGISTERED:
        atexit.register(_cleanup_active_pids)
        _ATEXIT_REGISTERED = True


class ProcessWatchdog:
    """Monitors a child engine process for RSS limits and /health hangs."""

    def __init__(
        self,
        config: WatchdogConfig,
        health_url: str,
        on_failure: Callable[[str], Awaitable[None]] | None = None,
    ) -> None:
        self.config = config
        self.health_url = health_url
        self.on_failure = on_failure
        self._pid: int | None = None
        self._monitor_task: asyncio.Task[None] | None = None
        self._last_healthy_ts: float = time.monotonic()
        self._prev_sigterm: Any = None
        self._prev_sigint: Any = None
        self._signals_installed = False

    @property
    def pid(self) -> int | None:
        return self._pid

    def attach(self, pid: int) -> None:
        """Attach watchdog to a running process PID."""
        _ensure_atexit_registered()
        self._pid = pid
        self._last_healthy_ts = time.monotonic()
        _ACTIVE_PIDS.add(pid)

    def detach(self) -> None:
        """Detach watchdog from the current PID."""
        if self._pid is not None:
            _ACTIVE_PIDS.discard(self._pid)
            self._pid = None

    def install_signal_handlers(self) -> None:
        """Install SIGTERM/SIGINT handlers that clean up tracked child processes."""
        if self._signals_installed:
            return
        try:
            self._prev_sigterm = signal.getsignal(signal.SIGTERM)
            self._prev_sigint = signal.getsignal(signal.SIGINT)

            def _handle_signal(signum: int, frame: Any) -> None:
                _cleanup_active_pids()
                prev = self._prev_sigterm if signum == signal.SIGTERM else self._prev_sigint
                if callable(prev):
                    prev(signum, frame)

            signal.signal(signal.SIGTERM, _handle_signal)
            signal.signal(signal.SIGINT, _handle_signal)
            self._signals_installed = True
        except (ValueError, OSError):
            # Not in main thread
            pass

    def check_rss_mb(self) -> float | None:
        """Return current RSS in MiB for the attached process, or None if unavailable."""
        if self._pid is None:
            return None
        try:
            proc = psutil.Process(self._pid)
            rss_bytes = proc.memory_info().rss
            for child in proc.children(recursive=True):
                with contextlib.suppress(psutil.NoSuchProcess, psutil.AccessDenied):
                    rss_bytes += child.memory_info().rss
            return float(rss_bytes) / (1024.0 * 1024.0)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return None

    async def check_health(self, client: httpx.AsyncClient) -> bool:
        """Probe the engine /health endpoint within health_timeout_s."""
        try:
            resp = await client.get(self.health_url, timeout=self.config.health_timeout_s)
            if resp.status_code == 200:
                self._last_healthy_ts = time.monotonic()
                return True
            return False
        except httpx.HTTPError:
            return False

    async def start_monitoring(self) -> None:
        """Start background polling task for RSS and health."""
        if self._monitor_task is not None and not self._monitor_task.done():
            return
        self._last_healthy_ts = time.monotonic()
        self._monitor_task = asyncio.create_task(self._poll_loop())

    async def stop_monitoring(self) -> None:
        """Stop background polling task."""
        if self._monitor_task is not None:
            self._monitor_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._monitor_task
            self._monitor_task = None

    async def _poll_loop(self) -> None:
        async with httpx.AsyncClient() as client:
            while self._pid is not None:
                rss_mb = self.check_rss_mb()
                if rss_mb is not None and rss_mb > float(self.config.rss_limit_mb):
                    reason = (
                        f"RSS {rss_mb:.1f} MiB exceeded limit {self.config.rss_limit_mb} MiB"
                    )
                    pid = self._pid
                    self.detach()
                    if pid is not None:
                        kill_process_tree(pid)
                    if self.on_failure is not None:
                        await self.on_failure(reason)
                    return

                healthy = await self.check_health(client)
                if not healthy:
                    elapsed = time.monotonic() - self._last_healthy_ts
                    if elapsed > self.config.health_timeout_s:
                        reason = f"/health unresponsive for {elapsed:.1f}s"
                        pid = self._pid
                        self.detach()
                        if pid is not None:
                            kill_process_tree(pid)
                        if self.on_failure is not None:
                            await self.on_failure(reason)
                        return

                await asyncio.sleep(self.config.poll_interval_s)


def parse_prometheus_metrics(text: str) -> dict[str, float]:
    """Parse Prometheus text exposition format into a flat metric->float mapping."""
    metrics: dict[str, float] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _PROM_LINE_RE.match(line)
        if not match:
            continue
        name, labels, val_str = match.groups()
        try:
            value = float(val_str)
        except ValueError:
            continue
        if labels is not None:
            full_key = f"{name}{{{labels}}}"
            metrics[full_key] = value
            metrics[name] = metrics.get(name, 0.0) + value
        else:
            metrics[name] = value
    return metrics


def extract_finish_reason(payload: dict[str, Any]) -> str | None:
    """Extract choices[0].finish_reason from an OpenAI /v1/completions payload."""
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    choice = choices[0]
    if not isinstance(choice, dict):
        return None
    reason = choice.get("finish_reason")
    return str(reason) if reason is not None else None


def parse_openai_completions_steps(
    payload: dict[str, Any],
    prompt_token_count: int | None = None,
) -> tuple[str, list[TokenLogprobStep]]:
    """Normalize OpenAI /v1/completions JSON response into (text, TokenLogprobStep list)."""
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return "", []

    choice = choices[0]
    if not isinstance(choice, dict):
        return "", []

    text = str(choice.get("text") or "")
    lp = choice.get("logprobs")
    if not isinstance(lp, dict):
        return text, []

    if prompt_token_count is None:
        usage = payload.get("usage")
        if isinstance(usage, dict) and isinstance(usage.get("prompt_tokens"), int):
            prompt_token_count = int(usage["prompt_tokens"])
        else:
            prompt_token_count = 0

    steps: list[TokenLogprobStep] = []
    content_list = lp.get("content")
    if isinstance(content_list, list) and content_list:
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
                TokenLogprobStep(
                    position=idx,
                    token=tok,
                    logprob=lp_val,
                    top_logprobs=top_map,
                    is_prompt_token=idx < prompt_token_count,
                )
            )
        return text, steps

    tokens = lp.get("tokens") or []
    token_logprobs = lp.get("token_logprobs") or []
    top_logprobs_list = lp.get("top_logprobs") or []

    for idx, tok in enumerate(tokens):
        raw_lp = token_logprobs[idx] if idx < len(token_logprobs) else None
        if raw_lp is None:
            continue
        lp_val = float(raw_lp)

        raw_top = top_logprobs_list[idx] if idx < len(top_logprobs_list) else None
        top_map = {}
        if isinstance(raw_top, dict):
            for k, v in raw_top.items():
                if v is not None:
                    top_map[str(k)] = float(v)
        if not top_map:
            top_map[str(tok)] = lp_val

        steps.append(
            TokenLogprobStep(
                position=idx,
                token=str(tok),
                logprob=lp_val,
                top_logprobs=top_map,
                is_prompt_token=idx < prompt_token_count,
            )
        )

    return text, steps


class EngineAdapter(ABC):
    """Abstract base class for inference engine adapters."""

    kind: EngineKind
    engine_version: str

    def __init__(
        self,
        config: EngineProfileConfig,
        watchdog_config: WatchdogConfig | None = None,
    ) -> None:
        self.config = config
        self.watchdog_config = watchdog_config or WatchdogConfig()
        self._mode: EngineMode = EngineMode.STRESS
        self._process: subprocess.Popen[bytes] | None = None
        self._watchdog: ProcessWatchdog | None = None
        self.engine_version = "0.1.0"

    @property
    def mode(self) -> EngineMode:
        return self._mode

    @property
    def port(self) -> int:
        return (
            self.config.oracle_port
            if self._mode == EngineMode.ORACLE
            else self.config.stress_port
        )

    @property
    def base_url(self) -> str:
        return f"http://{self.config.host}:{self.port}"

    @abstractmethod
    def build_launch_command(self, mode: EngineMode) -> list[str]:
        """Return CLI command to launch the engine in the requested mode."""

    @abstractmethod
    async def probe_capabilities(self) -> EngineCapabilities:
        """Probe and return the engine's supported capabilities."""

    def _build_launch_env(self) -> dict[str, str]:
        """Build subprocess environment variables for launching the engine."""
        env = os.environ.copy()
        env.update(self.config.env)
        return env

    async def start(self, mode: EngineMode) -> None:
        """Launch the engine subprocess in the specified mode and wait for /health."""
        await self.stop()
        self._mode = mode
        cmd = self.build_launch_command(mode)
        env = self._build_launch_env()

        self._process = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self._watchdog = ProcessWatchdog(
            config=self.watchdog_config,
            health_url=f"{self.base_url}/health",
        )
        self._watchdog.attach(self._process.pid)

        await self._wait_for_health()
        await self._watchdog.start_monitoring()

    async def stop(self) -> None:
        """Stop the engine subprocess and watchdog cleanly."""
        if self._watchdog is not None:
            await self._watchdog.stop_monitoring()
            pid = self._watchdog.pid
            self._watchdog.detach()
            if pid is not None:
                kill_process_tree(pid)
            self._watchdog = None

        if self._process is not None:
            kill_process_tree(self._process.pid)
            try:
                self._process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self._process.kill()
            self._process = None

    async def restart(self, mode: EngineMode) -> None:
        """Restart the engine in the requested mode."""
        await self.stop()
        await self.start(mode)

    async def reset_kv_state(self, *, hard: bool = False) -> None:
        """Reset engine KV-cache / internal state (restarts by default)."""
        await self.restart(self._mode)

    async def reset_state(self) -> None:
        """Reset engine KV-cache / internal state (delegates to reset_kv_state)."""
        await self.reset_kv_state()

    async def health_check(self) -> bool:
        """Check whether the engine /health endpoint returns HTTP 200."""
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.get(
                    f"{self.base_url}/health",
                    timeout=self.watchdog_config.health_timeout_s,
                )
                return resp.status_code == 200
        except httpx.HTTPError:
            return False

    async def scrape_metrics(self) -> dict[str, float]:
        """Scrape and parse Prometheus /metrics endpoint."""
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.get(
                    f"{self.base_url}/metrics",
                    timeout=self.watchdog_config.request_timeout_s,
                )
                if resp.status_code != 200:
                    return {}
                return parse_prometheus_metrics(resp.text)
        except httpx.HTTPError:
            return {}

    async def _wait_for_health(self) -> None:
        deadline = time.monotonic() + self.config.startup_timeout_s
        async with httpx.AsyncClient() as client:
            while time.monotonic() < deadline:
                if self._process is not None and self._process.poll() is not None:
                    raise RuntimeError(
                        f"Engine {self.kind} exited prematurely with code "
                        f"{self._process.returncode}"
                    )
                try:
                    resp = await client.get(f"{self.base_url}/health", timeout=2.0)
                    if resp.status_code == 200:
                        return
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(0.1)
        raise TimeoutError(
            f"Engine {self.kind} failed to become healthy within "
            f"{self.config.startup_timeout_s}s at {self.base_url}"
        )

    def _build_completions_payload(self, op: ScheduledOp, stream: bool) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.config.model,
            "prompt": op.prompt,
            "max_tokens": op.max_tokens,
            "temperature": op.temperature,
            "seed": op.seed,
            "logprobs": op.top_logprobs,
            "echo": op.echo,
            "stream": stream,
        }
        if op.cache_salt is not None:
            payload["cache_salt"] = op.cache_salt
        if op.json_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "kvfuzz_schema",
                    "schema": op.json_schema,
                },
            }
        return payload

    async def execute_op(
        self,
        op: ScheduledOp,
        client: httpx.AsyncClient,
    ) -> OpExecutionResult:
        """Execute a ScheduledOp against /v1/completions and normalize the result."""
        should_stream = op.kind == OpKind.STREAM_CANCEL or op.cancel_after_chunks is not None
        payload = self._build_completions_payload(op, stream=should_stream)
        start_ts = time.perf_counter()
        timeout = self.watchdog_config.request_timeout_s

        if should_stream:
            return await self._execute_streaming(op, client, payload, start_ts, timeout)

        try:
            resp = await client.post(
                f"{self.base_url}/v1/completions",
                json=payload,
                timeout=timeout,
            )
            latency_ms = (time.perf_counter() - start_ts) * 1000.0
            if resp.status_code >= 500:
                return OpExecutionResult(
                    op_id=op.op_id,
                    kind=op.kind,
                    success=False,
                    http_status=resp.status_code,
                    error=f"HTTP {resp.status_code}: {resp.text[:200]}",
                    latency_ms=latency_ms,
                )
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
            usage = data.get("usage")
            if op.echo and isinstance(usage, dict) and isinstance(usage.get("prompt_tokens"), int):
                prompt_toks = int(usage["prompt_tokens"])
            else:
                prompt_toks = len(op.prompt.split()) if op.echo else 0
            text, steps = parse_openai_completions_steps(
                data,
                prompt_token_count=prompt_toks if op.echo else 0,
            )
            return OpExecutionResult(
                op_id=op.op_id,
                kind=op.kind,
                success=True,
                http_status=resp.status_code,
                steps=steps,
                text=text,
                finish_reason=extract_finish_reason(data),
                latency_ms=latency_ms,
            )
        except httpx.TimeoutException as exc:
            return OpExecutionResult(
                op_id=op.op_id,
                kind=op.kind,
                success=False,
                error=f"Request timeout: {exc}",
                latency_ms=(time.perf_counter() - start_ts) * 1000.0,
            )
        except httpx.HTTPError as exc:
            return OpExecutionResult(
                op_id=op.op_id,
                kind=op.kind,
                success=False,
                error=f"HTTP error: {exc}",
                latency_ms=(time.perf_counter() - start_ts) * 1000.0,
            )

    async def _execute_streaming(
        self,
        op: ScheduledOp,
        client: httpx.AsyncClient,
        payload: dict[str, Any],
        start_ts: float,
        timeout: float,
    ) -> OpExecutionResult:
        chunks_seen = 0
        text_parts: list[str] = []
        steps: list[TokenLogprobStep] = []
        finish_reason: str | None = None
        cancelled = False
        cancel_after = op.cancel_after_chunks

        try:
            async with client.stream(
                "POST",
                f"{self.base_url}/v1/completions",
                json=payload,
                timeout=timeout,
            ) as resp:
                if resp.status_code != 200:
                    body = await resp.aread()
                    return OpExecutionResult(
                        op_id=op.op_id,
                        kind=op.kind,
                        success=False,
                        http_status=resp.status_code,
                        error=f"HTTP {resp.status_code}: {body.decode('utf-8', 'replace')[:200]}",
                        latency_ms=(time.perf_counter() - start_ts) * 1000.0,
                    )

                async for raw_line in resp.aiter_lines():
                    line = raw_line.strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break

                    chunks_seen += 1
                    try:
                        chunk_data = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    chunk_finish_reason = extract_finish_reason(chunk_data)
                    if chunk_finish_reason is not None:
                        finish_reason = chunk_finish_reason

                    chunk_text, chunk_steps = parse_openai_completions_steps(
                        chunk_data,
                        prompt_token_count=0,
                    )
                    if chunk_text:
                        text_parts.append(chunk_text)
                    for step in chunk_steps:
                        steps.append(
                            TokenLogprobStep(
                                position=len(steps),
                                token=step.token,
                                logprob=step.logprob,
                                top_logprobs=step.top_logprobs,
                                is_prompt_token=step.is_prompt_token,
                            )
                        )

                    if cancel_after is not None and chunks_seen >= cancel_after:
                        cancelled = True
                        break

            return OpExecutionResult(
                op_id=op.op_id,
                kind=op.kind,
                success=True,
                http_status=200,
                steps=steps,
                text="".join(text_parts),
                finish_reason=finish_reason,
                latency_ms=(time.perf_counter() - start_ts) * 1000.0,
                cancelled=cancelled,
            )
        except httpx.HTTPError as exc:
            return OpExecutionResult(
                op_id=op.op_id,
                kind=op.kind,
                success=False,
                error=f"Streaming HTTP error: {exc}",
                latency_ms=(time.perf_counter() - start_ts) * 1000.0,
                cancelled=cancelled,
            )


def create_adapter(
    config: KvfuzzConfig | EngineProfileConfig,
    watchdog_config: WatchdogConfig | None = None,
) -> EngineAdapter:
    """Factory that constructs the appropriate EngineAdapter for a config."""
    if isinstance(config, KvfuzzConfig):
        engine_cfg = config.engine
        wd_cfg = config.watchdog
    else:
        engine_cfg = config
        wd_cfg = watchdog_config or WatchdogConfig()

    if engine_cfg.kind == EngineKind.MOCK_BUGGY:
        from kvfuzz.engines.mock_buggy import MockBuggyAdapter

        return MockBuggyAdapter(engine_cfg, wd_cfg)
    if engine_cfg.kind == EngineKind.VLLM_METAL:
        from kvfuzz.engines.vllm_metal import VllmMetalAdapter

        return VllmMetalAdapter(engine_cfg, wd_cfg)
    if engine_cfg.kind == EngineKind.LLAMA_SERVER:
        from kvfuzz.engines.llama_server import LlamaServerAdapter

        return LlamaServerAdapter(engine_cfg, wd_cfg)
    if engine_cfg.kind == EngineKind.MLX_LM:
        from kvfuzz.engines.mlx_lm import MlxLmAdapter

        return MlxLmAdapter(engine_cfg, wd_cfg)

    raise ValueError(f"Unsupported engine kind: {engine_cfg.kind}")
