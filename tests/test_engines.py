"""Unit tests for engine adapters, parsers, watchdog, and mock_buggy server."""

from __future__ import annotations

import asyncio
import json
import math
import os
import socket

import httpx
import pytest

from kvfuzz.config import EngineProfileConfig, KvfuzzConfig, WatchdogConfig
from kvfuzz.engines import (
    ALL_BUG_MODES,
    LlamaServerAdapter,
    MlxLmAdapter,
    MockBuggyAdapter,
    MockServerManager,
    ProcessWatchdog,
    VllmMetalAdapter,
    create_adapter,
    create_mock_app,
    parse_llama_completion_steps,
    parse_openai_completions_steps,
    parse_prometheus_metrics,
)
from kvfuzz.schemas import (
    EngineKind,
    EngineMode,
    OpKind,
    ScheduledOp,
    TeacherForcingMode,
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_create_adapter_factory() -> None:
    for kind, expected_cls in [
        (EngineKind.MOCK_BUGGY, MockBuggyAdapter),
        (EngineKind.VLLM_METAL, VllmMetalAdapter),
        (EngineKind.LLAMA_SERVER, LlamaServerAdapter),
        (EngineKind.MLX_LM, MlxLmAdapter),
    ]:
        cfg = KvfuzzConfig(engine=EngineProfileConfig(kind=kind))
        adapter = create_adapter(cfg)
        assert isinstance(adapter, expected_cls)
        assert adapter.kind == kind


async def test_capability_probes_and_launch_commands() -> None:
    vllm = VllmMetalAdapter(EngineProfileConfig(kind=EngineKind.VLLM_METAL))
    vllm_caps = await vllm.probe_capabilities()
    assert vllm_caps.supports_echo_logprobs is True
    assert vllm_caps.supports_cache_salt is True
    assert vllm_caps.supports_json_schema is True
    assert vllm_caps.teacher_forcing_mode == TeacherForcingMode.NATIVE_ECHO
    oracle_cmd = vllm.build_launch_command(EngineMode.ORACLE)
    stress_cmd = vllm.build_launch_command(EngineMode.STRESS)
    assert "--disable-prefix-caching" in oracle_cmd
    assert "--gpu-memory-utilization" in oracle_cmd and "0.35" in oracle_cmd
    assert "--enable-prefix-caching" in stress_cmd
    assert "--max-num-batched-tokens" in stress_cmd and "128" in stress_cmd

    llama = LlamaServerAdapter(EngineProfileConfig(kind=EngineKind.LLAMA_SERVER))
    llama_caps = await llama.probe_capabilities()
    assert llama_caps.supports_echo_logprobs is False
    assert llama_caps.supports_cache_salt is False
    assert llama_caps.teacher_forcing_mode == TeacherForcingMode.CHECKPOINT_PREFIX
    oracle_cmd = llama.build_launch_command(EngineMode.ORACLE)
    stress_cmd = llama.build_launch_command(EngineMode.STRESS)
    assert "--parallel" in oracle_cmd and "1" in oracle_cmd
    assert "--parallel" in stress_cmd and "4" in stress_cmd

    mlx = MlxLmAdapter(EngineProfileConfig(kind=EngineKind.MLX_LM))
    mlx_caps = await mlx.probe_capabilities()
    assert mlx_caps.supports_echo_logprobs is False
    assert mlx_caps.supports_cache_salt is False
    assert mlx_caps.teacher_forcing_mode == TeacherForcingMode.CHECKPOINT_PREFIX
    assert "mlx_lm.server" in " ".join(mlx.build_launch_command(EngineMode.STRESS))


def test_parse_openai_completions_steps() -> None:
    payload = {
        "choices": [
            {
                "text": "hello world",
                "logprobs": {
                    "tokens": ["<bos>", "hello", "world"],
                    "token_logprobs": [None, -0.1, float("nan")],
                    "top_logprobs": [
                        None,
                        {"hello": -0.1, "hi": -2.3},
                        {"world": float("nan")},
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 2, "completion_tokens": 1},
    }
    text, steps = parse_openai_completions_steps(payload)
    assert text == "hello world"
    assert len(steps) == 2
    assert steps[0].position == 1
    assert steps[0].token == "hello"
    assert steps[0].is_prompt_token is True
    assert steps[0].top_logprobs["hi"] == pytest.approx(-2.3)
    assert steps[1].position == 2
    assert steps[1].is_prompt_token is False
    assert math.isnan(steps[1].logprob)


def test_parse_llama_completion_steps() -> None:
    payload = {
        "content": "abc",
        "completion_probabilities": [
            {
                "id": 1,
                "token": "abc",
                "logprob": -0.25,
                "top_logprobs": [
                    {"token": "abc", "logprob": -0.25},
                    {"token": "def", "logprob": -1.8},
                ],
            }
        ],
    }
    text, steps = parse_llama_completion_steps(payload)
    assert text == "abc"
    assert len(steps) == 1
    assert steps[0].token == "abc"
    assert steps[0].logprob == pytest.approx(-0.25)
    assert steps[0].top_logprobs == {"abc": -0.25, "def": -1.8}


def test_parse_prometheus_metrics() -> None:
    raw = """
    # HELP kvfuzz_requests_total Total requests
    # TYPE kvfuzz_requests_total counter
    kvfuzz_requests_total 42
    vllm:num_requests_running{model="qwen"} 3
    vllm:num_requests_running{model="other"} 2
    kvfuzz_latency_inf +Inf
    """
    parsed = parse_prometheus_metrics(raw)
    assert parsed["kvfuzz_requests_total"] == pytest.approx(42.0)
    assert parsed['vllm:num_requests_running{model="qwen"}'] == pytest.approx(3.0)
    assert parsed["vllm:num_requests_running"] == pytest.approx(5.0)
    assert math.isinf(parsed["kvfuzz_latency_inf"])


def test_watchdog_rss_and_attach_detach() -> None:
    wd = ProcessWatchdog(WatchdogConfig(), health_url="http://127.0.0.1:1/health")
    assert wd.check_rss_mb() is None
    wd.attach(os.getpid())
    rss = wd.check_rss_mb()
    assert rss is not None and rss > 0.0
    wd.detach()
    assert wd.check_rss_mb() is None


async def test_mock_buggy_endpoints_and_all_5_bugs() -> None:
    app = create_mock_app(mode=EngineMode.STRESS, block_size=16, num_cache_slots=4)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        health = await client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        # 1. block_boundary_corrupt
        await client.post("/config", json={"bug_modes": {k: False for k in ALL_BUG_MODES}})
        await client.post(
            "/config",
            json={"mode": "stress", "bug_modes": {"block_boundary_corrupt": True}},
        )
        await client.post("/reset")
        prefix = " ".join(f"p{i}" for i in range(16))
        r1 = await client.post(
            "/v1/completions",
            json={"prompt": f"{prefix} a0 a1", "max_tokens": 1, "echo": True, "logprobs": 5},
        )
        r2 = await client.post(
            "/v1/completions",
            json={"prompt": f"{prefix} b0 b1", "max_tokens": 1, "echo": True, "logprobs": 5},
        )
        assert r1.status_code == 200 and r2.status_code == 200
        # Compare against ORACLE mode
        await client.post("/config", json={"mode": "oracle"})
        r_oracle = await client.post(
            "/v1/completions",
            json={"prompt": f"{prefix} b0 b1", "max_tokens": 1, "echo": True, "logprobs": 5},
        )
        lp_stress = r2.json()["choices"][0]["logprobs"]["token_logprobs"][16]
        lp_oracle = r_oracle.json()["choices"][0]["logprobs"]["token_logprobs"][16]
        assert lp_stress - lp_oracle == pytest.approx(1.8, abs=1e-6)

        # 2. cancel_nan_poison (arm via state for ASGITransport; real SSE abort tested over TCP)
        await client.post("/reset")
        await client.post(
            "/config",
            json={
                "mode": "stress",
                "bug_modes": {
                    **{k: False for k in ALL_BUG_MODES},
                    "cancel_nan_poison": True,
                },
            },
        )
        app.state.mock_state.nan_poison_armed = True
        r_after_cancel = await client.post(
            "/v1/completions",
            json={"prompt": "after cancel", "max_tokens": 1, "logprobs": 5},
        )
        lp_nan = r_after_cancel.json()["choices"][0]["logprobs"]["token_logprobs"][0]
        assert math.isnan(lp_nan)

        # 3. canary_bleed
        await client.post("/reset")
        await client.post(
            "/config",
            json={
                "mode": "stress",
                "bug_modes": {
                    **{k: False for k in ALL_BUG_MODES},
                    "canary_bleed": True,
                },
            },
        )
        await client.post(
            "/v1/completions",
            json={"prompt": "secret canary_9999 write", "max_tokens": 1},
        )
        for idx in range(3):
            await client.post("/v1/completions", json={"prompt": f"filler {idx}", "max_tokens": 1})
        probe = await client.post(
            "/v1/completions",
            json={"prompt": "probe request", "max_tokens": 1, "logprobs": 5},
        )
        top_tok = probe.json()["choices"][0]["logprobs"]["tokens"][0]
        assert top_tok == "canary_9999"

        # 4. batch_overlap_race
        await client.post("/reset")
        await client.post(
            "/config",
            json={
                "mode": "stress",
                "bug_modes": {
                    **{k: False for k in ALL_BUG_MODES},
                    "batch_overlap_race": True,
                },
            },
        )
        seq_res = await client.post(
            "/v1/completions",
            json={"prompt": "race prompt", "max_tokens": 1, "logprobs": 5},
        )
        seq_tok = seq_res.json()["choices"][0]["logprobs"]["tokens"][0]
        c1, c2 = await asyncio.gather(
            client.post(
                "/v1/completions",
                json={"prompt": "race prompt", "max_tokens": 1, "logprobs": 5},
            ),
            client.post(
                "/v1/completions",
                json={"prompt": "other prompt", "max_tokens": 1, "logprobs": 5},
            ),
        )
        assert c1.json()["choices"][0]["logprobs"]["tokens"][0] != seq_tok
        assert c2.status_code == 200

        # 5. grammar_desync
        await client.post("/reset")
        await client.post(
            "/config",
            json={
                "mode": "stress",
                "bug_modes": {
                    **{k: False for k in ALL_BUG_MODES},
                    "grammar_desync": True,
                },
            },
        )
        schema_fmt = {"type": "json_schema", "json_schema": {"name": "t", "schema": {}}}
        solo = await client.post(
            "/v1/completions",
            json={"prompt": "json solo", "max_tokens": 1, "response_format": schema_fmt},
        )
        json.loads(solo.json()["choices"][0]["text"])  # valid JSON
        g1, _ = await asyncio.gather(
            client.post(
                "/v1/completions",
                json={"prompt": "json mix", "max_tokens": 1, "response_format": schema_fmt},
            ),
            client.post(
                "/v1/completions",
                json={"prompt": "unconstrained", "max_tokens": 1},
            ),
        )
        with pytest.raises(json.JSONDecodeError):
            json.loads(g1.json()["choices"][0]["text"])

        metrics_resp = await client.get("/metrics")
        assert metrics_resp.status_code == 200
        metrics = parse_prometheus_metrics(metrics_resp.text)
        assert metrics["kvfuzz_requests_total"] > 0


async def test_mock_server_manager_subprocess_lifecycle() -> None:
    port = _free_port()
    mgr = MockServerManager(port=port, mode=EngineMode.STRESS)
    try:
        await mgr.start()
        assert await mgr.adapter.health_check() is True
        caps = await mgr.adapter.probe_capabilities()
        assert caps.supports_echo_logprobs is True

        async with httpx.AsyncClient() as client:
            res = await mgr.adapter.execute_op(
                ScheduledOp(
                    op_id="op-1",
                    kind=OpKind.DECODE_CHECK,
                    prompt="hello world",
                    max_tokens=2,
                ),
                client,
            )
            assert res.success is True
            assert len(res.steps) == 2

        metrics = await mgr.adapter.scrape_metrics()
        assert metrics["kvfuzz_requests_total"] >= 1.0
        await mgr.reset()

        # Verify real TCP SSE mid-stream cancel triggers cancel_nan_poison
        await mgr.set_bug_modes(
            {**{k: False for k in ALL_BUG_MODES}, "cancel_nan_poison": True},
            mode=EngineMode.STRESS,
        )
        async with httpx.AsyncClient() as client:
            cancel_res = await mgr.adapter.execute_op(
                ScheduledOp(
                    op_id="op-cancel",
                    kind=OpKind.STREAM_CANCEL,
                    prompt="cancel mid stream",
                    max_tokens=10,
                    cancel_after_chunks=1,
                ),
                client,
            )
            assert cancel_res.success is True
            assert cancel_res.cancelled is True

            await asyncio.sleep(0.05)
            after_res = await mgr.adapter.execute_op(
                ScheduledOp(
                    op_id="op-after-cancel",
                    kind=OpKind.DECODE_CHECK,
                    prompt="after real tcp cancel",
                    max_tokens=1,
                ),
                client,
            )
            assert after_res.success is True
            assert math.isnan(after_res.steps[0].logprob)
    finally:
        await mgr.stop()


async def test_mock_buggy_reset_kv_state() -> None:
    port = _free_port()
    mgr = MockServerManager(port=port, mode=EngineMode.STRESS)
    try:
        await mgr.start()
        assert mgr.adapter._process is not None
        initial_pid = mgr.adapter._process.pid

        async with httpx.AsyncClient() as client:
            await mgr.adapter.execute_op(
                ScheduledOp(
                    op_id="op-canary",
                    kind=OpKind.DECODE_CHECK,
                    prompt="secret canary_4242 write",
                    max_tokens=1,
                ),
                client,
            )

        metrics_before = await mgr.adapter.scrape_metrics()
        assert metrics_before["kvfuzz_requests_total"] >= 1.0

        # Soft reset uses POST /reset (same process PID) and clears state
        await mgr.adapter.reset_kv_state(hard=False)
        assert mgr.adapter._process is not None
        assert mgr.adapter._process.pid == initial_pid
        metrics_after_soft = await mgr.adapter.scrape_metrics()
        assert metrics_after_soft["kvfuzz_requests_total"] == pytest.approx(0.0)

        # Verify canary slot was cleared by POST /reset
        async with httpx.AsyncClient() as client:
            for idx in range(4):
                res = await mgr.adapter.execute_op(
                    ScheduledOp(
                        op_id=f"op-fill-{idx}",
                        kind=OpKind.DECODE_CHECK,
                        prompt=f"filler {idx}",
                        max_tokens=1,
                    ),
                    client,
                )
                assert res.steps[0].token != "canary_4242"

        # Hard reset restarts the subprocess (new PID)
        await mgr.adapter.reset_kv_state(hard=True)
        assert mgr.adapter._process is not None
        assert mgr.adapter._process.pid != initial_pid
    finally:
        await mgr.stop()


async def test_llama_server_reset_kv_state(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = LlamaServerAdapter(EngineProfileConfig(kind=EngineKind.LLAMA_SERVER))
    adapter._mode = EngineMode.STRESS
    restart_modes: list[EngineMode] = []

    async def fake_restart(mode: EngineMode) -> None:
        restart_modes.append(mode)

    monkeypatch.setattr(adapter, "restart", fake_restart)

    await adapter.reset_kv_state(hard=False)
    await adapter.reset_kv_state(hard=True)
    assert restart_modes == [EngineMode.STRESS, EngineMode.STRESS]


async def test_vllm_metal_reset_kv_state_and_dev_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = EngineProfileConfig(kind=EngineKind.VLLM_METAL)
    default_adapter = VllmMetalAdapter(cfg)
    assert default_adapter.enable_dev_mode is False
    assert "VLLM_SERVER_DEV_MODE" not in default_adapter._build_launch_env()

    dev_adapter = VllmMetalAdapter(cfg, enable_dev_mode=True)
    assert dev_adapter.enable_dev_mode is True
    assert dev_adapter._build_launch_env()["VLLM_SERVER_DEV_MODE"] == "1"
    dev_adapter._mode = EngineMode.STRESS

    restart_calls: list[EngineMode] = []
    post_urls: list[str] = []
    post_behavior: dict[str, object] = {"status": 200, "exc": None}

    async def fake_restart(mode: EngineMode) -> None:
        restart_calls.append(mode)

    class FakeAsyncClient:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        async def __aenter__(self) -> FakeAsyncClient:
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        async def post(self, url: str, timeout: float = 0.0) -> httpx.Response:
            post_urls.append(url)
            exc = post_behavior["exc"]
            if isinstance(exc, Exception):
                raise exc
            return httpx.Response(status_code=int(post_behavior["status"]))  # type: ignore[arg-type]

    monkeypatch.setattr(dev_adapter, "restart", fake_restart)
    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)

    # 1. hard=False + HTTP 200 -> calls POST /reset_prefix_cache, no restart
    await dev_adapter.reset_kv_state(hard=False)
    assert post_urls == [f"{dev_adapter.base_url}/reset_prefix_cache"]
    assert restart_calls == []

    # 2. hard=False + non-200 -> falls back to restart
    post_behavior["status"] = 404
    await dev_adapter.reset_kv_state(hard=False)
    assert len(post_urls) == 2
    assert restart_calls == [EngineMode.STRESS]

    # 3. hard=False + httpx.HTTPError -> falls back to restart
    post_behavior["exc"] = httpx.ConnectError("boom")
    await dev_adapter.reset_kv_state(hard=False)
    assert len(post_urls) == 3
    assert restart_calls == [EngineMode.STRESS, EngineMode.STRESS]

    # 4. hard=True -> restarts directly without POST /reset_prefix_cache
    post_behavior["exc"] = None
    post_behavior["status"] = 200
    await dev_adapter.reset_kv_state(hard=True)
    assert len(post_urls) == 3
    assert restart_calls == [EngineMode.STRESS, EngineMode.STRESS, EngineMode.STRESS]
