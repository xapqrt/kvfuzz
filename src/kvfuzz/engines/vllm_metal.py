"""vLLM-Metal engine adapter with ORACLE vs STRESS launch args and capability probe."""

from __future__ import annotations

import httpx

from kvfuzz.config import EngineProfileConfig, WatchdogConfig
from kvfuzz.engines.base import EngineAdapter
from kvfuzz.schemas import (
    EngineCapabilities,
    EngineKind,
    EngineMode,
    TeacherForcingMode,
)


class VllmMetalAdapter(EngineAdapter):
    """Adapter for vLLM / vLLM-Metal OpenAI-compatible inference server."""

    kind = EngineKind.VLLM_METAL

    def __init__(
        self,
        config: EngineProfileConfig,
        watchdog_config: WatchdogConfig | None = None,
        enable_dev_mode: bool = False,
    ) -> None:
        super().__init__(config, watchdog_config)
        self.engine_version = "vllm-metal"
        self.enable_dev_mode = enable_dev_mode

    def _build_launch_env(self) -> dict[str, str]:
        env = super()._build_launch_env()
        if self.enable_dev_mode:
            env["VLLM_SERVER_DEV_MODE"] = "1"
        return env

    async def reset_kv_state(self, *, hard: bool = False) -> None:
        """Reset vLLM-Metal prefix cache via POST /reset_prefix_cache, or restart."""
        if not hard:
            try:
                async with httpx.AsyncClient() as client:
                    resp = await client.post(
                        f"{self.base_url}/reset_prefix_cache",
                        timeout=self.watchdog_config.health_timeout_s,
                    )
                    if resp.status_code == 200:
                        return
            except httpx.HTTPError:
                pass
        await self.restart(self._mode)

    def build_launch_command(self, mode: EngineMode) -> list[str]:
        port = self.config.oracle_port if mode == EngineMode.ORACLE else self.config.stress_port
        cmd = (
            list(self.config.command)
            if self.config.command
            else ["vllm", "serve", self.config.model]
        )
        cmd.extend(
            [
                "--host",
                self.config.host,
                "--port",
                str(port),
                "--gpu-memory-utilization",
                "0.35",
                "--max-model-len",
                str(self.config.max_model_len),
                "--block-size",
                str(self.config.block_size),
            ]
        )
        if mode == EngineMode.ORACLE:
            cmd.extend(["--max-num-seqs", "1", "--disable-prefix-caching"])
        else:
            cmd.extend(
                [
                    "--max-num-seqs",
                    "8",
                    "--max-num-batched-tokens",
                    "128",
                    "--enable-prefix-caching",
                ]
            )
        cmd.extend(self.config.extra_args)
        return cmd

    async def scrape_metrics(self) -> dict[str, float]:
        """Scrape Prometheus /metrics and normalize vLLM KV/prefix/preemption counters."""
        metrics = await super().scrape_metrics()
        if not metrics:
            return metrics
        if "vllm:prefix_cache_hits_total" in metrics:
            metrics["prefix_cache_hits"] = metrics["vllm:prefix_cache_hits_total"]
        if "vllm:prefix_cache_queries_total" in metrics:
            metrics["prefix_cache_queries"] = metrics["vllm:prefix_cache_queries_total"]
        if "vllm:prompt_tokens_cached_total" in metrics:
            metrics["prompt_tokens_cached"] = metrics["vllm:prompt_tokens_cached_total"]
        if "vllm:num_preemptions_total" in metrics:
            metrics["preemptions"] = metrics["vllm:num_preemptions_total"]
        if "vllm:kv_cache_usage_perc" in metrics:
            metrics["kv_cache_usage_perc"] = metrics["vllm:kv_cache_usage_perc"]
        return metrics

    async def probe_capabilities(self) -> EngineCapabilities:
        """Probe vLLM-Metal capabilities including /version, /metrics, and echo logprobs."""
        supports_metrics = True
        supports_echo = True
        try:
            async with httpx.AsyncClient() as client:
                ver_resp = await client.get(f"{self.base_url}/version", timeout=2.0)
                if ver_resp.status_code == 200:
                    data = ver_resp.json()
                    if isinstance(data, dict) and "version" in data:
                        self.engine_version = str(data["version"])
                    probe_resp = await client.post(
                        f"{self.base_url}/v1/completions",
                        json={
                            "model": self.config.model,
                            "prompt": "a b c d",
                            "max_tokens": 1,
                            "temperature": 0.0,
                            "seed": 42,
                            "logprobs": 5,
                            "echo": True,
                        },
                        timeout=10.0,
                    )
                    if probe_resp.status_code == 200:
                        probe_json = probe_resp.json()
                        choices = probe_json.get("choices") or []
                        if choices and isinstance(choices[0], dict):
                            lp = choices[0].get("logprobs") or {}
                            top_lps = lp.get("top_logprobs") or []
                            supports_echo = len(top_lps) >= 2 and any(
                                isinstance(t, dict) and len(t) > 0 for t in top_lps[:-1]
                            )
                met_resp = await client.get(f"{self.base_url}/metrics", timeout=2.0)
                supports_metrics = met_resp.status_code == 200
        except httpx.HTTPError:
            pass

        return EngineCapabilities(
            supports_echo_logprobs=supports_echo,
            supports_cache_salt=True,
            supports_json_schema=True,
            supports_metrics_endpoint=supports_metrics,
            teacher_forcing_mode=(
                TeacherForcingMode.NATIVE_ECHO
                if supports_echo
                else TeacherForcingMode.CHECKPOINT_PREFIX
            ),
        )
