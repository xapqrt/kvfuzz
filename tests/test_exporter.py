"""Tests for standalone zero-dependency reproducer exporter."""

from __future__ import annotations

import json
import math
import os
import socket
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest

from kvfuzz.config import EngineProfileConfig, WatchdogConfig
from kvfuzz.engines.mock_buggy import ALL_BUG_MODES, MockBuggyAdapter
from kvfuzz.fuzzer.prompts import make_aligned_prompt
from kvfuzz.minimizer.exporter import export_bug_report
from kvfuzz.schemas import (
    BugClass,
    BugReport,
    EngineKind,
    EngineMode,
    OpExecutionResult,
    OpKind,
    Schedule,
    ScheduledOp,
    TeacherForcingMode,
    TimingClassification,
    TokenLogprobStep,
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.mark.asyncio
async def test_exported_repro_runs_with_empty_pythonpath(tmp_path: Path) -> None:
    """Generated repro_<id>.py must run with PYTHONPATH='' and exit 1 on bug, 0 when fixed."""
    oracle_port = _free_port()
    stress_port = _free_port()
    engine_cfg = EngineProfileConfig(
        kind=EngineKind.MOCK_BUGGY,
        model="mock-tiny-lm",
        oracle_port=oracle_port,
        stress_port=stress_port,
        block_size=16,
    )
    oracle_adapter = MockBuggyAdapter(engine_cfg, WatchdogConfig())
    stress_adapter = MockBuggyAdapter(engine_cfg, WatchdogConfig())
    await oracle_adapter.start(EngineMode.ORACLE)
    await stress_adapter.start(EngineMode.STRESS)

    try:
        op_a = ScheduledOp(
            op_id="op_a",
            kind=OpKind.DECODE_CHECK,
            delay_ms=0,
            prompt=make_aligned_prompt(16, seed=11),
            max_tokens=1,
            check_against_oracle=True,
        )
        op_b = ScheduledOp(
            op_id="op_b",
            kind=OpKind.DECODE_CHECK,
            delay_ms=0,
            prompt=make_aligned_prompt(16, seed=22),
            max_tokens=1,
            check_against_oracle=True,
        )
        sched = Schedule(schedule_id="exp_sched", seed=1, ops=[op_a, op_b])

        async with httpx.AsyncClient() as client:
            base_a = await oracle_adapter.execute_op(op_a, client)
            base_b = await oracle_adapter.execute_op(op_b, client)

        report = BugReport(
            bug_id="bug_race_001",
            engine=EngineKind.MOCK_BUGGY,
            engine_version="0.1.0-mock",
            teacher_forcing_mode=TeacherForcingMode.NATIVE_ECHO,
            bug_class=BugClass.HIGH_MARGIN_ARGMAX_FLIP,
            timing_class=TimingClassification.CONCURRENT_RACE,
            victim_op_id="op_b",
            first_divergent_pos=0,
            max_coarse_kl_lower_bound=1.25,
            max_linf_error=3.45,
            margin_at_flip=0.92,
            repro_rate=1.0,
            original_op_count=24,
            minimized_op_count=2,
            schedule=sched,
            minimized_schedule=sched,
        )

        repro_path, issue_path = export_bug_report(
            report,
            output_dir=tmp_path,
            oracle_baselines={"op_a": base_a, "op_b": base_b},
            default_base_url=stress_adapter.base_url,
        )
        assert repro_path.exists()
        assert issue_path.exists()
        assert "kvfuzz" not in repro_path.read_text(encoding="utf-8")
        assert "Bug Class" in issue_path.read_text(encoding="utf-8")

        env = dict(os.environ)
        env["PYTHONPATH"] = ""

        # Bug active -> exits 1
        await stress_adapter.set_bug_modes(
            {m: (m == "batch_overlap_race") for m in ALL_BUG_MODES},
            mode=EngineMode.STRESS,
        )
        proc_fail = subprocess.run(
            [sys.executable, str(repro_path), "--base-url", stress_adapter.base_url],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_fail.returncode == 1, proc_fail.stdout + proc_fail.stderr
        assert "coarse_kl_lower_bound" in proc_fail.stdout
        assert "linf_shared" in proc_fail.stdout

        # Bug disabled -> exits 0
        await stress_adapter.set_bug_modes(
            {m: False for m in ALL_BUG_MODES},
            mode=EngineMode.STRESS,
        )
        proc_ok = subprocess.run(
            [sys.executable, str(repro_path), "--base-url", stress_adapter.base_url],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_ok.returncode == 0, proc_ok.stdout + proc_ok.stderr
    finally:
        await stress_adapter.stop()
        await oracle_adapter.stop()


def test_exported_repro_stops_decode_metric_accumulation_at_first_divergence(
    tmp_path: Path,
) -> None:
    """repro_<id>.py must stop accumulating decode metrics at first_divergent_pos."""
    op = ScheduledOp(
        op_id="decode_0",
        kind=OpKind.DECODE_CHECK,
        delay_ms=0,
        prompt="hello",
        max_tokens=4,
        check_against_oracle=True,
    )
    sched = Schedule(schedule_id="decode_sched", seed=7, ops=[op])

    ref_res = OpExecutionResult(
        op_id="decode_0",
        kind=OpKind.DECODE_CHECK,
        success=True,
        text="abcd",
        steps=[
            TokenLogprobStep(
                position=0,
                token="a",
                logprob=math.log(0.9),
                top_logprobs={"a": math.log(0.9), "z": math.log(0.05)},
                is_prompt_token=False,
            ),
            TokenLogprobStep(
                position=1,
                token="b",
                logprob=math.log(0.75),
                top_logprobs={"b": math.log(0.75), "x": math.log(0.20)},
                is_prompt_token=False,
            ),
            TokenLogprobStep(
                position=2,
                token="c",
                logprob=math.log(0.99),
                top_logprobs={"c": math.log(0.99), "y": math.log(0.001)},
                is_prompt_token=False,
            ),
            TokenLogprobStep(
                position=3,
                token="d",
                logprob=math.log(0.99),
                top_logprobs={"d": math.log(0.99), "w": math.log(0.001)},
                is_prompt_token=False,
            ),
        ],
    )

    cand_payload = {
        "choices": [
            {
                "text": "axyz",
                "logprobs": {
                    "tokens": ["a", "x", "y", "w"],
                    "token_logprobs": [
                        math.log(0.9),
                        math.log(0.55),
                        math.log(0.99),
                        math.log(0.99),
                    ],
                    "top_logprobs": [
                        {"a": math.log(0.9), "z": math.log(0.05)},
                        {"x": math.log(0.55), "b": math.log(0.40)},
                        # Huge post-flip drift at pos 2 and 3 that must NOT be accumulated
                        {"y": math.log(0.99), "c": math.log(0.001)},
                        {"w": math.log(0.99), "d": math.log(0.001)},
                    ],
                },
            }
        ]
    }

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            if self.path.endswith("/reset"):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"{}")
                return
            body = json.dumps(cand_payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        report = BugReport(
            bug_id="bug_decode_cutoff",
            engine=EngineKind.MOCK_BUGGY,
            engine_version="0.1.0",
            teacher_forcing_mode=TeacherForcingMode.NATIVE_ECHO,
            bug_class=BugClass.HIGH_MARGIN_ARGMAX_FLIP,
            timing_class=TimingClassification.STATELESS_SINGLE_OP,
            victim_op_id="decode_0",
            first_divergent_pos=1,
            max_coarse_kl_lower_bound=0.2,
            max_linf_error=0.6,
            margin_at_flip=0.55,
            repro_rate=1.0,
            original_op_count=1,
            minimized_op_count=1,
            schedule=sched,
            minimized_schedule=sched,
        )
        repro_path, _ = export_bug_report(
            report,
            output_dir=tmp_path,
            oracle_baselines={"decode_0": ref_res},
            default_base_url=f"http://127.0.0.1:{port}",
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = ""
        proc = subprocess.run(
            [sys.executable, str(repro_path)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 1, proc.stdout + proc.stderr
        # Positions 0 and 1 are reported; positions 2 and 3 (post-flip drift) are cut off
        lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("decode_0")]
        assert len(lines) == 2, proc.stdout
        assert "   0 " in lines[0]
        assert "   1 " in lines[1]
    finally:
        server.shutdown()
        server.server_close()
