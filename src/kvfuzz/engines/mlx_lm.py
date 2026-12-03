"""mlx-lm server adapter with ORACLE vs STRESS launch args and capability probe."""

from __future__ import annotations

import sys
from typing import Any

import httpx

from kvfuzz.config import EngineProfileConfig, WatchdogConfig
from kvfuzz.engines.base import EngineAdapter
from kvfuzz.schemas import (
    EngineCapabilities,
    EngineKind,
    EngineMode,
    ScheduledOp,
    TeacherForcingMode,
)


class MlxLmAdapter(EngineAdapter):
    """Adapter for Apple Silicon mlx_lm.server."""

    kind = EngineKind.MLX_LM

    def __init__(
        self,
        config: EngineProfileConfig,
        watchdog_config: WatchdogConfig | None = None,
    ) -> None:
        super().__init__(config, watchdog_config)
        self.engine_version = "mlx-lm"

    def build_launch_command(self, mode: EngineMode) -> list[str]:
        port = self.config.oracle_port if mode == EngineMode.ORACLE else self.config.stress_port
        cmd = (
            list(self.config.command)
            if self.config.command
            else [sys.executable, "-m", "mlx_lm.server", "--model", self.config.model]
        )
        cmd.extend(
            [
                "--host",
                self.config.host,
                "--port",
                str(port),
                "--max-tokens",
                str(self.config.max_model_len),
            ]
        )
        cmd.extend(self.config.extra_args)
        return cmd

    async def probe_capabilities(self) -> EngineCapabilities:
        supports_metrics = False
        try:
            async with httpx.AsyncClient() as client:
                met_resp = await client.get(f"{self.base_url}/metrics", timeout=2.0)
                supports_metrics = met_resp.status_code == 200
        except httpx.HTTPError:
            pass

        return EngineCapabilities(
            supports_echo_logprobs=False,
            supports_cache_salt=False,
            supports_json_schema=False,
            supports_metrics_endpoint=supports_metrics,
            teacher_forcing_mode=TeacherForcingMode.CHECKPOINT_PREFIX,
        )

    def _build_completions_payload(self, op: ScheduledOp, stream: bool) -> dict[str, Any]:
        payload = super()._build_completions_payload(op, stream=stream)
        payload.pop("cache_salt", None)
        payload.pop("response_format", None)
        payload["echo"] = False
        return payload
