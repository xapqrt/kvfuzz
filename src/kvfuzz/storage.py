"""Async SQLite WAL storage for kvfuzz baselines, corpus, coverage, and bug reports."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Self

import aiosqlite
from pydantic import BaseModel, ConfigDict

from kvfuzz.schemas import BugReport, OpExecutionResult, Schedule, TeacherForcingMode


class CoverageTransitionRecord(BaseModel):
    """Stored coverage transition entry."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    transition_key: str
    schedule_id: str
    peak_coarse_kl: float
    hit_count: int
    updated_at: str


class KvfuzzStorage:
    """Async SQLite WAL store for oracle baselines, corpus, coverage, and bugs."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self._conn: aiosqlite.Connection | None = None

    async def __aenter__(self) -> Self:
        await self.initialize()
        return self

    async def __aexit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        await self.close()

    @property
    def conn(self) -> aiosqlite.Connection:
        """Return active SQLite connection, raising if not initialized."""
        if self._conn is None:
            raise RuntimeError("KvfuzzStorage is not initialized; call initialize() first.")
        return self._conn

    async def initialize(self) -> None:
        """Open SQLite connection, enable WAL mode, and create tables."""
        if self._conn is not None:
            return
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(str(self.db_path))
        await self._conn.execute("PRAGMA journal_mode=WAL;")
        await self._conn.execute("PRAGMA synchronous=NORMAL;")
        await self._conn.execute("PRAGMA foreign_keys=ON;")
        await self._create_tables()
        await self._conn.commit()

    async def close(self) -> None:
        """Close the SQLite connection."""
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    async def get_journal_mode(self) -> str:
        """Return the current SQLite journal_mode pragma value."""
        async with self.conn.execute("PRAGMA journal_mode;") as cursor:
            row = await cursor.fetchone()
            return str(row[0]) if row is not None else ""

    async def _create_tables(self) -> None:
        await self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS oracle_baselines (
                cache_key TEXT PRIMARY KEY,
                engine TEXT NOT NULL,
                model TEXT NOT NULL,
                teacher_forcing_mode TEXT NOT NULL,
                engine_env_fingerprint TEXT NOT NULL DEFAULT '',
                prompt TEXT NOT NULL,
                result_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS corpus_schedules (
                schedule_id TEXT PRIMARY KEY,
                seed INTEGER NOT NULL,
                parent_id TEXT,
                schedule_json TEXT NOT NULL,
                peak_coarse_kl REAL NOT NULL DEFAULT 0.0,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS coverage_transitions (
                transition_key TEXT PRIMARY KEY,
                schedule_id TEXT NOT NULL,
                peak_coarse_kl REAL NOT NULL DEFAULT 0.0,
                hit_count INTEGER NOT NULL DEFAULT 1,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS bug_reports (
                bug_id TEXT PRIMARY KEY,
                bug_class TEXT NOT NULL,
                timing_class TEXT NOT NULL,
                victim_op_id TEXT NOT NULL,
                repro_rate REAL NOT NULL,
                report_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        async with self.conn.execute("PRAGMA table_info(oracle_baselines);") as cursor:
            cols = {str(row[1]) for row in await cursor.fetchall()}
        if "engine_env_fingerprint" not in cols:
            await self.conn.execute(
                "ALTER TABLE oracle_baselines "
                "ADD COLUMN engine_env_fingerprint TEXT NOT NULL DEFAULT '';"
            )

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(UTC).isoformat()

    async def save_oracle_baseline(
        self,
        cache_key: str,
        engine: str,
        model: str,
        teacher_forcing_mode: TeacherForcingMode,
        prompt: str,
        result: OpExecutionResult,
        engine_env_fingerprint: str = "",
    ) -> None:
        """Insert or replace a clean oracle baseline trace."""
        await self.conn.execute(
            """
            INSERT OR REPLACE INTO oracle_baselines (
                cache_key, engine, model, teacher_forcing_mode,
                engine_env_fingerprint, prompt, result_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                cache_key,
                engine,
                model,
                str(teacher_forcing_mode),
                engine_env_fingerprint,
                prompt,
                result.model_dump_json(),
                self._now_iso(),
            ),
        )
        await self.conn.commit()

    async def get_oracle_baseline(
        self,
        cache_key: str,
        engine_env_fingerprint: str | None = None,
    ) -> OpExecutionResult | None:
        """Fetch a cached oracle baseline trace by cache_key (and optional env fingerprint)."""
        if engine_env_fingerprint is not None:
            query = (
                "SELECT result_json FROM oracle_baselines "
                "WHERE cache_key = ? AND engine_env_fingerprint = ?"
            )
            params: tuple[str, ...] = (cache_key, engine_env_fingerprint)
        else:
            query = "SELECT result_json FROM oracle_baselines WHERE cache_key = ?"
            params = (cache_key,)
        async with self.conn.execute(query, params) as cursor:
            row = await cursor.fetchone()
            if row is None:
                return None
            return OpExecutionResult.model_validate_json(str(row[0]))

    async def save_corpus_schedule(
        self,
        schedule: Schedule,
        peak_coarse_kl: float = 0.0,
    ) -> None:
        """Insert or update a schedule in the fuzzing corpus."""
        await self.conn.execute(
            """
            INSERT OR REPLACE INTO corpus_schedules (
                schedule_id, seed, parent_id, schedule_json, peak_coarse_kl, created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                schedule.schedule_id,
                schedule.seed,
                schedule.parent_id,
                schedule.model_dump_json(),
                peak_coarse_kl,
                self._now_iso(),
            ),
        )
        await self.conn.commit()

    async def get_corpus_schedule(self, schedule_id: str) -> Schedule | None:
        """Fetch a schedule by schedule_id."""
        async with self.conn.execute(
            "SELECT schedule_json FROM corpus_schedules WHERE schedule_id = ?",
            (schedule_id,),
        ) as cursor:
            row = await cursor.fetchone()
            if row is None:
                return None
            return Schedule.model_validate_json(str(row[0]))

    async def list_corpus_schedules(self) -> list[Schedule]:
        """Return all schedules in the corpus ordered by creation time."""
        async with self.conn.execute(
            "SELECT schedule_json FROM corpus_schedules ORDER BY created_at ASC"
        ) as cursor:
            rows = await cursor.fetchall()
            return [Schedule.model_validate_json(str(row[0])) for row in rows]

    async def upsert_coverage_transition(
        self,
        transition_key: str,
        schedule_id: str,
        peak_coarse_kl: float,
    ) -> None:
        """Record a coverage transition, retaining the highest peak_coarse_kl."""
        now = self._now_iso()
        existing = await self.get_coverage_transition(transition_key)
        if existing is None:
            await self.conn.execute(
                """
                INSERT INTO coverage_transitions (
                    transition_key, schedule_id, peak_coarse_kl, hit_count, updated_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (transition_key, schedule_id, peak_coarse_kl, 1, now),
            )
        else:
            best_kl = max(existing.peak_coarse_kl, peak_coarse_kl)
            best_schedule_id = (
                schedule_id if peak_coarse_kl > existing.peak_coarse_kl else existing.schedule_id
            )
            await self.conn.execute(
                """
                UPDATE coverage_transitions
                SET schedule_id = ?, peak_coarse_kl = ?, hit_count = ?, updated_at = ?
                WHERE transition_key = ?
                """,
                (best_schedule_id, best_kl, existing.hit_count + 1, now, transition_key),
            )
        await self.conn.commit()

    async def get_coverage_transition(
        self,
        transition_key: str,
    ) -> CoverageTransitionRecord | None:
        """Fetch a coverage transition record by key."""
        async with self.conn.execute(
            """
            SELECT transition_key, schedule_id, peak_coarse_kl, hit_count, updated_at
            FROM coverage_transitions
            WHERE transition_key = ?
            """,
            (transition_key,),
        ) as cursor:
            row = await cursor.fetchone()
            if row is None:
                return None
            return CoverageTransitionRecord(
                transition_key=str(row[0]),
                schedule_id=str(row[1]),
                peak_coarse_kl=float(row[2]),
                hit_count=int(row[3]),
                updated_at=str(row[4]),
            )

    async def list_coverage_transitions(self) -> list[CoverageTransitionRecord]:
        """List all recorded coverage transitions."""
        async with self.conn.execute(
            """
            SELECT transition_key, schedule_id, peak_coarse_kl, hit_count, updated_at
            FROM coverage_transitions
            ORDER BY updated_at ASC
            """
        ) as cursor:
            rows = await cursor.fetchall()
            return [
                CoverageTransitionRecord(
                    transition_key=str(r[0]),
                    schedule_id=str(r[1]),
                    peak_coarse_kl=float(r[2]),
                    hit_count=int(r[3]),
                    updated_at=str(r[4]),
                )
                for r in rows
            ]

    async def save_bug_report(self, report: BugReport) -> None:
        """Insert or replace a BugReport."""
        await self.conn.execute(
            """
            INSERT OR REPLACE INTO bug_reports (
                bug_id, bug_class, timing_class, victim_op_id, repro_rate, report_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                report.bug_id,
                str(report.bug_class),
                str(report.timing_class),
                report.victim_op_id,
                report.repro_rate,
                report.model_dump_json(),
                self._now_iso(),
            ),
        )
        await self.conn.commit()

    async def get_bug_report(self, bug_id: str) -> BugReport | None:
        """Fetch a BugReport by bug_id."""
        async with self.conn.execute(
            "SELECT report_json FROM bug_reports WHERE bug_id = ?",
            (bug_id,),
        ) as cursor:
            row = await cursor.fetchone()
            if row is None:
                return None
            return BugReport.model_validate_json(str(row[0]))

    async def list_bug_reports(self) -> list[BugReport]:
        """List all stored BugReports."""
        async with self.conn.execute(
            "SELECT report_json FROM bug_reports ORDER BY created_at ASC"
        ) as cursor:
            rows = await cursor.fetchall()
            return [BugReport.model_validate_json(str(row[0])) for row in rows]
