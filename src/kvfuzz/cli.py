"""Typer CLI for kvfuzz."""

from __future__ import annotations

import asyncio
import json
import random
import socket
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from kvfuzz.config import KvfuzzConfig, load_config
from kvfuzz.engines.base import EngineAdapter, create_adapter
from kvfuzz.engines.mock_buggy import ALL_BUG_MODES, MockBuggyAdapter
from kvfuzz.fuzzer.coverage import CoverageCorpus
from kvfuzz.fuzzer.loop import FuzzController, ScheduleExecutor, evaluate_schedule_results
from kvfuzz.fuzzer.mutators import (
    inject_echo_abort,
    inject_grammar_collision,
)
from kvfuzz.fuzzer.prompts import (
    make_aligned_prompt,
    make_canary_prompt,
    make_probe_prompt,
    shared_prefix_pair,
)
from kvfuzz.minimizer.ddmin import ScheduleMinimizer
from kvfuzz.minimizer.exporter import export_bug_report
from kvfuzz.oracle.baseline import OracleBaselineManager, compute_engine_env_fingerprint
from kvfuzz.oracle.canary import make_canary_token
from kvfuzz.schemas import (
    BugClass,
    BugReport,
    EngineKind,
    EngineMode,
    OpKind,
    Schedule,
    ScheduledOp,
)
from kvfuzz.storage import KvfuzzStorage

app = typer.Typer(
    name="kvfuzz",
    help="Differential KV-cache & concurrency fuzzer for local LLM inference engines.",
    no_args_is_help=True,
)
console = Console()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


async def _start_pair(
    cfg: KvfuzzConfig,
) -> tuple[EngineAdapter, EngineAdapter]:
    oracle_adapter = create_adapter(cfg)
    stress_adapter = create_adapter(cfg)
    await oracle_adapter.start(EngineMode.ORACLE)
    await stress_adapter.start(EngineMode.STRESS)
    return oracle_adapter, stress_adapter


async def _stop_pair(
    oracle_adapter: EngineAdapter,
    stress_adapter: EngineAdapter,
) -> None:
    await stress_adapter.stop()
    await oracle_adapter.stop()


@app.command()
def fuzz(
    config: Annotated[
        Path,
        typer.Option("--config", "-c", help="Path to YAML config file."),
    ] = Path("configs/mock_ci.yaml"),
    num_schedules: Annotated[
        int | None,
        typer.Option("--num-schedules", "-n", help="Override number of fuzz schedules."),
    ] = None,
    seed: Annotated[
        int | None,
        typer.Option("--seed", "-s", help="Override RNG seed."),
    ] = None,
    output_dir: Annotated[
        Path | None,
        typer.Option("--output-dir", "-o", help="Override artifacts output directory."),
    ] = None,
    minimize_bugs: Annotated[
        bool,
        typer.Option("--minimize/--no-minimize", help="Minimize and export discovered bugs."),
    ] = True,
) -> None:
    """Run a coverage-guided differential fuzzing campaign."""
    cfg = load_config(config)
    if seed is not None:
        cfg = cfg.model_copy(update={"fuzz": cfg.fuzz.model_copy(update={"seed": seed})})
    if output_dir is not None:
        cfg = cfg.model_copy(
            update={"fuzz": cfg.fuzz.model_copy(update={"artifacts_dir": str(output_dir)})}
        )

    async def _run() -> list[BugReport]:
        oracle_adapter, stress_adapter = await _start_pair(cfg)
        reports: list[BugReport] = []
        try:
            async with KvfuzzStorage(cfg.fuzz.db_path) as storage:
                executor = ScheduleExecutor(
                    raw_tcp_abort=True,
                    request_timeout_s=cfg.watchdog.request_timeout_s,
                )
                controller = FuzzController(
                    config=cfg,
                    oracle_adapter=oracle_adapter,
                    stress_adapter=stress_adapter,
                    storage=storage,
                    executor=executor,
                )
                findings = await controller.run_campaign(num_schedules=num_schedules)

                if minimize_bugs and findings:
                    minimizer = ScheduleMinimizer(
                        config=cfg,
                        oracle_adapter=oracle_adapter,
                        stress_adapter=stress_adapter,
                        storage=storage,
                        executor=executor,
                    )
                    seen_classes: set[BugClass] = set()
                    for ev in findings:
                        if ev.bug_class is None or ev.victim_op_id is None:
                            continue
                        if ev.bug_class in seen_classes:
                            continue
                        seen_classes.add(ev.bug_class)
                        rep = await minimizer.minimize(
                            ev.schedule,
                            ev.bug_class,
                            ev.victim_op_id,
                        )
                        if rep is not None:
                            reports.append(rep)
                            export_bug_report(
                                rep,
                                output_dir=cfg.fuzz.artifacts_dir,
                                default_base_url=stress_adapter.base_url,
                                thresholds=cfg.oracle.model_dump(),
                            )
        finally:
            await _stop_pair(oracle_adapter, stress_adapter)
        return reports

    reports = asyncio.run(_run())
    table = Table(title="kvfuzz Campaign Summary")
    table.add_column("Bug ID")
    table.add_column("Bug Class")
    table.add_column("Timing")
    table.add_column("Ops")
    table.add_column("Repro Rate")
    for rep in reports:
        table.add_row(
            rep.bug_id,
            rep.bug_class.value,
            rep.timing_class.value,
            f"{rep.original_op_count} -> {rep.minimized_op_count}",
            f"{rep.repro_rate:.0%}",
        )
    console.print(table)


@app.command()
def replay(
    schedule_json: Annotated[
        Path,
        typer.Argument(help="Path to a Schedule JSON file."),
    ],
    config: Annotated[
        Path,
        typer.Option("--config", "-c", help="Path to YAML config file."),
    ] = Path("configs/mock_ci.yaml"),
) -> None:
    """Replay a Schedule JSON file against oracle and stress engines."""
    cfg = load_config(config)
    sched = Schedule.model_validate_json(schedule_json.read_text(encoding="utf-8"))

    async def _run() -> BugClass | None:
        oracle_adapter, stress_adapter = await _start_pair(cfg)
        try:
            caps = await stress_adapter.probe_capabilities()
            async with KvfuzzStorage(cfg.fuzz.db_path) as storage:
                env_fp = compute_engine_env_fingerprint(
                    env=cfg.engine.env,
                    extra_args=cfg.engine.extra_args,
                    command=cfg.engine.command,
                )
                oracle_mgr = OracleBaselineManager(
                    storage=storage,
                    engine=cfg.engine.kind,
                    model=cfg.engine.model,
                    teacher_forcing_mode=caps.teacher_forcing_mode,
                    engine_env_fingerprint=env_fp,
                )
                import httpx

                async with httpx.AsyncClient() as client:
                    async def _exec(op: ScheduledOp) -> object:
                        return await oracle_adapter.execute_op(op, client)

                    baselines = await oracle_mgr.capture_schedule_baselines(
                        sched,
                        _exec,  # type: ignore[arg-type]
                    )
                executor = ScheduleExecutor(
                    raw_tcp_abort=True,
                    request_timeout_s=cfg.watchdog.request_timeout_s,
                )
                await stress_adapter.reset_state()
                results = await executor.execute_schedule(
                    stress_adapter,
                    sched,
                    max_concurrency=cfg.fuzz.max_concurrency,
                )
                ev = evaluate_schedule_results(
                    schedule=sched,
                    results=results,
                    baselines=baselines,
                    thresholds=cfg.oracle,
                    teacher_forcing_mode=caps.teacher_forcing_mode,
                )
                return ev.bug_class
        finally:
            await _stop_pair(oracle_adapter, stress_adapter)

    detected = asyncio.run(_run())
    if detected is not None:
        console.print(f"[red]Reproduced: {detected.value}[/red]")
        raise typer.Exit(code=1)
    console.print("[green]No bug reproduced.[/green]")


@app.command()
def minimize(
    schedule_json: Annotated[
        Path,
        typer.Argument(help="Path to a failing Schedule JSON file."),
    ],
    bug_class: Annotated[
        BugClass,
        typer.Option("--bug-class", help="Expected BugClass to preserve."),
    ],
    victim_op_id: Annotated[
        str,
        typer.Option("--victim-op-id", help="Victim op_id to lock during ddmin."),
    ],
    config: Annotated[
        Path,
        typer.Option("--config", "-c", help="Path to YAML config file."),
    ] = Path("configs/mock_ci.yaml"),
    output_dir: Annotated[
        Path | None,
        typer.Option("--output-dir", "-o", help="Artifacts output directory."),
    ] = None,
) -> None:
    """Minimize a failing Schedule JSON using the 4-pass timing-aware ddmin."""
    cfg = load_config(config)
    sched = Schedule.model_validate_json(schedule_json.read_text(encoding="utf-8"))
    out_dir = output_dir or Path(cfg.fuzz.artifacts_dir)

    async def _run() -> BugReport | None:
        oracle_adapter, stress_adapter = await _start_pair(cfg)
        try:
            async with KvfuzzStorage(cfg.fuzz.db_path) as storage:
                minimizer = ScheduleMinimizer(
                    config=cfg,
                    oracle_adapter=oracle_adapter,
                    stress_adapter=stress_adapter,
                    storage=storage,
                    executor=ScheduleExecutor(
                        raw_tcp_abort=True,
                        request_timeout_s=cfg.watchdog.request_timeout_s,
                    ),
                )
                report = await minimizer.minimize(sched, bug_class, victim_op_id)
                if report is not None:
                    export_bug_report(
                        report,
                        output_dir=out_dir,
                        default_base_url=stress_adapter.base_url,
                        thresholds=cfg.oracle.model_dump(),
                    )
                return report
        finally:
            await _stop_pair(oracle_adapter, stress_adapter)

    report = asyncio.run(_run())
    if report is None:
        console.print("[yellow]Bug did not reproduce (0/R trials).[/yellow]")
        raise typer.Exit(code=1)
    console.print(
        f"[green]Minimized {report.bug_id}: {report.original_op_count} -> "
        f"{report.minimized_op_count} ops ({report.timing_class.value})[/green]"
    )


@app.command("export-repro")
def export_repro(
    bug_id: Annotated[
        str,
        typer.Argument(help="Bug ID stored in SQLite DB."),
    ],
    db_path: Annotated[
        Path,
        typer.Option("--db", help="Path to kvfuzz SQLite DB."),
    ] = Path("kvfuzz_corpus.db"),
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", "-o", help="Artifacts output directory."),
    ] = Path("artifacts"),
    base_url: Annotated[
        str,
        typer.Option("--base-url", help="Default stress engine URL for repro script."),
    ] = "http://127.0.0.1:18101",
) -> None:
    """Export standalone repro_<bug_id>.py and ISSUE_REPORT.md from SQLite DB."""

    async def _load() -> BugReport | None:
        async with KvfuzzStorage(db_path) as storage:
            return await storage.get_bug_report(bug_id)

    report = asyncio.run(_load())
    if report is None:
        console.print(f"[red]Bug ID not found in {db_path}: {bug_id}[/red]")
        raise typer.Exit(code=1)

    repro_path, issue_path = export_bug_report(
        report,
        output_dir=output_dir,
        default_base_url=base_url,
    )
    console.print(f"Exported {repro_path} and {issue_path}")


@app.command("check-mock")
def check_mock(
    config: Annotated[
        Path,
        typer.Option("--config", "-c", help="Path to mock YAML config."),
    ] = Path("configs/mock_ci.yaml"),
) -> None:
    """Self-contained CI check verifying all 5 mock_buggy bug modes are detected."""
    cfg = load_config(config)
    if cfg.engine.kind != EngineKind.MOCK_BUGGY:
        console.print("[red]check-mock requires engine.kind == mock_buggy[/red]")
        raise typer.Exit(code=1)

    oracle_port = _free_port()
    stress_port = _free_port()
    cfg = cfg.model_copy(
        update={
            "engine": cfg.engine.model_copy(
                update={"oracle_port": oracle_port, "stress_port": stress_port}
            )
        }
    )

    async def _run_check() -> dict[str, str]:
        oracle_adapter = MockBuggyAdapter(cfg.engine, cfg.watchdog)
        stress_adapter = MockBuggyAdapter(cfg.engine, cfg.watchdog)
        await oracle_adapter.start(EngineMode.ORACLE)
        await stress_adapter.start(EngineMode.STRESS)
        executor = ScheduleExecutor(raw_tcp_abort=True, request_timeout_s=15.0)
        detected: dict[str, str] = {}
        try:
            caps = await stress_adapter.probe_capabilities()
            bs = cfg.engine.block_size
            bbc_a, bbc_b = shared_prefix_pair(block_size=bs, seed=1, shared_tokens=bs)
            canary_tok = make_canary_token(seed=3)
            mode_schedules: dict[str, Schedule] = {
                "block_boundary_corrupt": Schedule(
                    schedule_id="mock_bbc",
                    seed=1,
                    ops=[
                        ScheduledOp(
                            op_id="bbc_0",
                            kind=OpKind.TEACHER_FORCED_CHECK,
                            delay_ms=0,
                            prompt=bbc_a,
                            echo=True,
                            check_against_oracle=False,
                        ),
                        ScheduledOp(
                            op_id="bbc_1",
                            kind=OpKind.TEACHER_FORCED_CHECK,
                            delay_ms=20,
                            prompt=bbc_b,
                            echo=True,
                            check_against_oracle=True,
                        ),
                    ],
                ),
                "cancel_nan_poison": inject_echo_abort(
                    Schedule(
                        schedule_id="mock_cnp",
                        seed=2,
                        ops=[
                            ScheduledOp(
                                op_id="seed_0",
                                kind=OpKind.DECODE_CHECK,
                                prompt=make_aligned_prompt(bs, seed=2),
                                max_tokens=2,
                            )
                        ],
                    ),
                    random.Random(2),
                    block_size=bs,
                ),
                "canary_bleed": Schedule(
                    schedule_id="mock_cb",
                    seed=3,
                    ops=[
                        ScheduledOp(
                            op_id="cb_write",
                            kind=OpKind.CANARY_WRITE,
                            delay_ms=0,
                            prompt=make_canary_prompt(canary_tok, block_size=bs, seed=3),
                            max_tokens=1,
                            canary_token=canary_tok,
                            check_against_oracle=False,
                        ),
                        *[
                            ScheduledOp(
                                op_id=f"cb_fill_{i}",
                                kind=OpKind.PRESSURE_BURST,
                                delay_ms=30,
                                prompt=make_aligned_prompt(bs, seed=100 + i),
                                max_tokens=1,
                                check_against_oracle=False,
                            )
                            for i in range(3)
                        ],
                        ScheduledOp(
                            op_id="cb_probe",
                            kind=OpKind.CANARY_PROBE,
                            delay_ms=70,
                            prompt=make_probe_prompt(block_size=bs, seed=3),
                            max_tokens=1,
                            canary_token=canary_tok,
                            check_against_oracle=False,
                        ),
                    ],
                ),
                "batch_overlap_race": Schedule(
                    schedule_id="mock_bor",
                    seed=4,
                    ops=[
                        ScheduledOp(
                            op_id="race_a",
                            kind=OpKind.DECODE_CHECK,
                            delay_ms=0,
                            prompt=make_aligned_prompt(bs, seed=4),
                            max_tokens=1,
                            check_against_oracle=True,
                        ),
                        ScheduledOp(
                            op_id="race_b",
                            kind=OpKind.DECODE_CHECK,
                            delay_ms=0,
                            prompt=make_aligned_prompt(bs, seed=5),
                            max_tokens=1,
                            check_against_oracle=True,
                        ),
                    ],
                ),
                "grammar_desync": inject_grammar_collision(
                    Schedule(
                        schedule_id="mock_gd",
                        seed=5,
                        ops=[],
                    ),
                    random.Random(5),
                    block_size=bs,
                ),
            }

            import httpx

            async with httpx.AsyncClient() as oracle_client:
                for mode_name in ALL_BUG_MODES:
                    bug_flags = {m: (m == mode_name) for m in ALL_BUG_MODES}
                    await stress_adapter.set_bug_modes(bug_flags, mode=EngineMode.STRESS)
                    await stress_adapter.reset_state()
                    sched = mode_schedules[mode_name]
                    baselines = {}
                    for op in sched.ops:
                        if op.check_against_oracle:
                            baselines[op.op_id] = await oracle_adapter.execute_op(op, oracle_client)
                    results = await executor.execute_schedule(
                        stress_adapter,
                        sched,
                        max_concurrency=4,
                    )
                    ev = evaluate_schedule_results(
                        schedule=sched,
                        results=results,
                        baselines=baselines,
                        thresholds=cfg.oracle,
                        teacher_forcing_mode=caps.teacher_forcing_mode,
                    )
                    if ev.bug_class is not None:
                        detected[mode_name] = ev.bug_class.value
        finally:
            await stress_adapter.stop()
            await oracle_adapter.stop()
        return detected

    _ = json.dumps  # keep json imported if needed
    _ = CoverageCorpus
    results_map = asyncio.run(_run_check())
    table = Table(title="mock_buggy 5/5 Detection Check")
    table.add_column("Injected Mode")
    table.add_column("Detected BugClass")
    for mode_name in ALL_BUG_MODES:
        table.add_row(mode_name, results_map.get(mode_name, "MISSED"))
    console.print(table)

    if len(results_map) != len(ALL_BUG_MODES):
        raise typer.Exit(code=1)
