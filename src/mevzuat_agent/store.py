"""SQLite checkpoint store, one database per run (``runs/<run_id>.db``, WAL mode).

Every model turn and every tool round is committed before the loop moves on, so a run that dies at any
point can be resumed from its own database. The ``messages`` table is append-only (triggers reject UPDATE
and DELETE): a resumed agent replays exactly the bytes the API saw before the crash.
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id       TEXT PRIMARY KEY,
    profile_json TEXT NOT NULL,
    config_json  TEXT NOT NULL,
    status       TEXT NOT NULL,           -- running | completed | partial | failed
    note         TEXT,
    report_md    TEXT,
    created_at   REAL NOT NULL,
    updated_at   REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS tasks (
    task_id     TEXT PRIMARY KEY,
    run_id      TEXT NOT NULL REFERENCES runs(run_id),
    role        TEXT NOT NULL,            -- planner | worker | reporter
    position    INTEGER NOT NULL,
    title       TEXT NOT NULL,
    focus       TEXT NOT NULL DEFAULT '',
    -- pending | running | done | max_turns | no_progress | budget | refused | failed
    status      TEXT NOT NULL,
    reason      TEXT,
    summary     TEXT,
    created_at  REAL NOT NULL,
    updated_at  REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id       TEXT NOT NULL,
    task_id      TEXT NOT NULL REFERENCES tasks(task_id),
    seq          INTEGER NOT NULL,
    role         TEXT NOT NULL,           -- user | assistant
    content_json TEXT NOT NULL,           -- exactly what is sent to the API on the next turn
    stop_reason  TEXT,                    -- assistant turns only
    created_at   REAL NOT NULL,
    UNIQUE (task_id, seq)
);
CREATE TRIGGER IF NOT EXISTS messages_no_update BEFORE UPDATE ON messages
BEGIN SELECT RAISE(ABORT, 'messages are append-only'); END;
CREATE TRIGGER IF NOT EXISTS messages_no_delete BEFORE DELETE ON messages
BEGIN SELECT RAISE(ABORT, 'messages are append-only'); END;
CREATE TABLE IF NOT EXISTS model_calls (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id             TEXT NOT NULL,
    task_id            TEXT NOT NULL,
    turn               INTEGER NOT NULL,
    model              TEXT NOT NULL,
    response_model     TEXT,
    stop_reason        TEXT,
    input_tokens       INTEGER NOT NULL,
    output_tokens      INTEGER NOT NULL,
    cache_read_tokens  INTEGER NOT NULL,
    cache_write_tokens INTEGER NOT NULL,
    cost_usd           REAL NOT NULL,
    attempts           INTEGER NOT NULL,
    duration_ms        INTEGER NOT NULL,
    created_at         REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS tool_calls (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id      TEXT NOT NULL,
    task_id     TEXT NOT NULL,
    tool_use_id TEXT NOT NULL,
    name        TEXT NOT NULL,
    input_json  TEXT NOT NULL,
    output      TEXT NOT NULL,
    is_error    INTEGER NOT NULL,
    rejected    INTEGER NOT NULL DEFAULT 0, -- record_finding refused by the citation verifier
    duration_ms INTEGER NOT NULL,
    created_at  REAL NOT NULL,
    UNIQUE (task_id, tool_use_id)
);
CREATE TABLE IF NOT EXISTS findings (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id         TEXT NOT NULL,
    task_id        TEXT NOT NULL,
    tool_use_id    TEXT NOT NULL,
    obligation     TEXT NOT NULL,
    applies        INTEGER NOT NULL,
    status         TEXT NOT NULL,         -- uygun | eksik | belirsiz
    reasoning      TEXT NOT NULL,
    action         TEXT NOT NULL,
    citations_json TEXT NOT NULL,         -- verified citations only
    created_at     REAL NOT NULL,
    UNIQUE (task_id, tool_use_id)         -- a resumed run that re-executes a tool call never duplicates
);
CREATE TABLE IF NOT EXISTS events (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id    TEXT NOT NULL,
    task_id   TEXT,
    kind      TEXT NOT NULL,
    data_json TEXT NOT NULL,
    ts        REAL NOT NULL
);
"""

UNFINISHED = frozenset({"pending", "running", "budget", "failed"})


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


@dataclass
class Task:
    task_id: str
    role: str
    position: int
    title: str
    focus: str
    status: str
    reason: str | None
    summary: str | None


@dataclass
class StoredMessage:
    seq: int
    role: str
    content: Any
    stop_reason: str | None

    def api(self) -> dict[str, Any]:
        return {"role": self.role, "content": self.content}


class Store:
    def __init__(self, path: str | Path, run_id: str) -> None:
        self.path = Path(path)
        self.run_id = run_id
        self.conn = sqlite3.connect(self.path, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.executescript(SCHEMA)

    @classmethod
    def open(cls, runs_dir: str | Path, run_id: str, *, create: bool = False) -> Store:
        path = Path(runs_dir) / f"{run_id}.db"
        if not create and not path.exists():
            raise FileNotFoundError(f"no run database at {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        return cls(path, run_id)

    def close(self) -> None:
        self.conn.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            yield self.conn
        except BaseException:
            self.conn.execute("ROLLBACK")
            raise
        self.conn.execute("COMMIT")

    # runs ---------------------------------------------------------------------------------------------
    def create_run(self, profile_json: str, config_json: str) -> None:
        now = time.time()
        self.conn.execute(
            "INSERT INTO runs (run_id, profile_json, config_json, status, created_at, updated_at) "
            "VALUES (?, ?, ?, 'running', ?, ?)",
            (self.run_id, profile_json, config_json, now, now),
        )

    def run(self) -> sqlite3.Row:
        row = self.conn.execute("SELECT * FROM runs WHERE run_id = ?", (self.run_id,)).fetchone()
        if row is None:
            raise KeyError(f"run {self.run_id} not found in {self.path}")
        return row

    def update_run(self, **fields: Any) -> None:
        fields["updated_at"] = time.time()
        cols = ", ".join(f"{k} = ?" for k in fields)
        self.conn.execute(f"UPDATE runs SET {cols} WHERE run_id = ?", (*fields.values(), self.run_id))

    # tasks --------------------------------------------------------------------------------------------
    def add_task(self, task_id: str, role: str, position: int, title: str, focus: str = "") -> None:
        now = time.time()
        self.conn.execute(
            "INSERT OR IGNORE INTO tasks (task_id, run_id, role, position, title, focus, status, created_at, "
            "updated_at) VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, ?)",
            (task_id, self.run_id, role, position, title, focus, now, now),
        )

    def tasks(self, role: str | None = None) -> list[Task]:
        sql = "SELECT * FROM tasks"
        args: tuple[Any, ...] = ()
        if role:
            sql += " WHERE role = ?"
            args = (role,)
        rows = self.conn.execute(sql + " ORDER BY position, task_id", args).fetchall()
        return [_task(r) for r in rows]

    def task(self, task_id: str) -> Task | None:
        row = self.conn.execute("SELECT * FROM tasks WHERE task_id = ?", (task_id,)).fetchone()
        return _task(row) if row else None

    def update_task(self, task_id: str, **fields: Any) -> None:
        fields["updated_at"] = time.time()
        cols = ", ".join(f"{k} = ?" for k in fields)
        self.conn.execute(f"UPDATE tasks SET {cols} WHERE task_id = ?", (*fields.values(), task_id))

    # messages -----------------------------------------------------------------------------------------
    def messages(self, task_id: str) -> list[StoredMessage]:
        rows = self.conn.execute(
            "SELECT seq, role, content_json, stop_reason FROM messages WHERE task_id = ? ORDER BY seq",
            (task_id,),
        ).fetchall()
        return [
            StoredMessage(r["seq"], r["role"], json.loads(r["content_json"]), r["stop_reason"]) for r in rows
        ]

    def _append(
        self, conn: sqlite3.Connection, task_id: str, role: str, content: Any, stop: str | None
    ) -> int:
        seq = conn.execute(
            "SELECT COALESCE(MAX(seq), 0) + 1 FROM messages WHERE task_id = ?", (task_id,)
        ).fetchone()[0]
        conn.execute(
            "INSERT INTO messages (run_id, task_id, seq, role, content_json, stop_reason, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (self.run_id, task_id, seq, role, _json(content), stop, time.time()),
        )
        return seq

    def append_user(self, task_id: str, content: Any) -> int:
        with self.transaction() as conn:
            return self._append(conn, task_id, "user", content, None)

    def close_turn(
        self,
        task_id: str,
        content: Any | None,
        *,
        status: str | None = None,
        reason: str | None = None,
        summary: str | None = None,
    ) -> None:
        """Persist a tool round (or nudge) and, when the task ends here, its final status, atomically."""
        with self.transaction() as conn:
            if content is not None:
                self._append(conn, task_id, "user", content, None)
            if status is not None:
                conn.execute(
                    "UPDATE tasks SET status = ?, reason = ?, summary = COALESCE(?, summary), updated_at = ? "
                    "WHERE task_id = ?",
                    (status, reason, summary, time.time(), task_id),
                )

    def commit_assistant_turn(self, task_id: str, content: list[dict[str, Any]], call: dict[str, Any]) -> int:
        """The assistant turn and its usage row in one transaction."""
        with self.transaction() as conn:
            seq = self._append(conn, task_id, "assistant", content, call["stop_reason"])
            conn.execute(
                "INSERT INTO model_calls (run_id, task_id, turn, model, response_model, stop_reason, "
                "input_tokens, output_tokens, cache_read_tokens, cache_write_tokens, cost_usd, attempts, "
                "duration_ms, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    self.run_id, task_id, call["turn"], call["model"], call["response_model"],
                    call["stop_reason"], call["input_tokens"], call["output_tokens"],
                    call["cache_read_tokens"], call["cache_write_tokens"], call["cost_usd"],
                    call["attempts"], call["duration_ms"], time.time(),
                ),
            )  # fmt: skip
            return seq

    # tools and findings -------------------------------------------------------------------------------
    def record_tool_call(
        self,
        task_id: str,
        tool_use_id: str,
        name: str,
        tool_input: Any,
        output: str,
        *,
        is_error: bool,
        rejected: bool,
        duration_ms: int,
    ) -> None:
        self.conn.execute(
            "INSERT INTO tool_calls (run_id, task_id, tool_use_id, name, input_json, output, is_error, "
            "rejected, "
            "duration_ms, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT (task_id, tool_use_id) DO UPDATE SET output = excluded.output, "
            "is_error = excluded.is_error, rejected = excluded.rejected, duration_ms = excluded.duration_ms",
            (self.run_id, task_id, tool_use_id, name, _json(tool_input), output, int(is_error), int(rejected),
             duration_ms, time.time()),
        )  # fmt: skip

    def add_finding(self, task_id: str, tool_use_id: str, finding: dict[str, Any]) -> bool:
        """Insert a verified finding; returns False if this tool call was already recorded."""
        cursor = self.conn.execute(
            "INSERT OR IGNORE INTO findings (run_id, task_id, tool_use_id, obligation, applies, status, "
            "reasoning, "
            "action, citations_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                self.run_id, task_id, tool_use_id, finding["obligation"], int(finding["applies"]),
                finding["status"], finding["reasoning"], finding["action"], _json(finding["citations"]),
                time.time(),
            ),
        )  # fmt: skip
        return cursor.rowcount == 1

    def findings(self, task_id: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT f.*, t.title AS task_title FROM findings f JOIN tasks t USING (task_id)"
        args: tuple[Any, ...] = ()
        if task_id:
            sql += " WHERE f.task_id = ?"
            args = (task_id,)
        rows = self.conn.execute(sql + " ORDER BY t.position, f.id", args).fetchall()
        return [
            {
                "id": r["id"],
                "task_id": r["task_id"],
                "task_title": r["task_title"],
                "tool_use_id": r["tool_use_id"],
                "obligation": r["obligation"],
                "applies": bool(r["applies"]),
                "status": r["status"],
                "reasoning": r["reasoning"],
                "action": r["action"],
                "citations": json.loads(r["citations_json"]),
            }
            for r in rows
        ]

    def event(self, kind: str, task_id: str | None = None, **data: Any) -> None:
        self.conn.execute(
            "INSERT INTO events (run_id, task_id, kind, data_json, ts) VALUES (?, ?, ?, ?, ?)",
            (self.run_id, task_id, kind, _json(data), time.time()),
        )

    def count_events(self, *kinds: str) -> int:
        marks = ", ".join("?" for _ in kinds)
        return self.conn.execute(f"SELECT COUNT(*) FROM events WHERE kind IN ({marks})", kinds).fetchone()[0]

    # aggregates ---------------------------------------------------------------------------------------
    def spend(self) -> tuple[float, int]:
        row = self.conn.execute(
            "SELECT COALESCE(SUM(cost_usd), 0), "
            "COALESCE(SUM(input_tokens + output_tokens + cache_read_tokens "
            "+ cache_write_tokens), 0) FROM model_calls"
        ).fetchone()
        return float(row[0]), int(row[1])

    def task_stats(self) -> dict[str, dict[str, Any]]:
        stats: dict[str, dict[str, Any]] = {}
        for r in self.conn.execute(
            "SELECT task_id, COUNT(*) AS turns, "
            "SUM(input_tokens + cache_read_tokens + cache_write_tokens) AS inp, "
            "SUM(output_tokens) AS out, SUM(cost_usd) AS cost, SUM(attempts - 1) AS retries "
            "FROM model_calls GROUP BY task_id"
        ):
            stats[r["task_id"]] = {
                "turns": r["turns"],
                "input_tokens": r["inp"] or 0,
                "output_tokens": r["out"] or 0,
                "cost_usd": r["cost"] or 0.0,
                "retries": r["retries"] or 0,
            }
        for r in self.conn.execute(
            "SELECT task_id, COUNT(*) AS calls, SUM(is_error) AS errors, SUM(rejected) AS rejected, "
            "SUM(name = 'record_finding') AS record_calls FROM tool_calls GROUP BY task_id"
        ):
            s = stats.setdefault(r["task_id"], {})
            s.update(
                tool_calls=r["calls"],
                tool_errors=r["errors"] or 0,
                rejected=r["rejected"] or 0,
                record_calls=r["record_calls"] or 0,
            )
        for r in self.conn.execute("SELECT task_id, COUNT(*) AS n FROM findings GROUP BY task_id"):
            stats.setdefault(r["task_id"], {})["findings"] = r["n"]
        return stats


def _task(row: sqlite3.Row) -> Task:
    return Task(
        task_id=row["task_id"],
        role=row["role"],
        position=row["position"],
        title=row["title"],
        focus=row["focus"],
        status=row["status"],
        reason=row["reason"],
        summary=row["summary"],
    )
