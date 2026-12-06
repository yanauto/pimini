from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pimini.timeutil import iso_cst


@dataclass(frozen=True)
class CheckpointRecord:
    task_id: str
    step: int
    status: str
    payload: dict[str, Any]
    updated_at_cst: str


class DurableStore:
    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        # WAL + FULL synchronous guarantees committed checkpoints survive SIGKILL.
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=FULL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS task_checkpoints (
                    task_id TEXT NOT NULL,
                    step INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    updated_at_cst TEXT NOT NULL,
                    PRIMARY KEY (task_id, step)
                );

                CREATE TABLE IF NOT EXISTS idempotency_keys (
                    idem_key TEXT PRIMARY KEY,
                    task_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    created_at_cst TEXT NOT NULL
                );
                """
            )

    @staticmethod
    def make_idempotency_key(task_id: str, action: str, payload: Any) -> str:
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        raw = f"{task_id}|{action}|{canonical}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def save_checkpoint(
        self,
        task_id: str,
        step: int,
        status: str,
        payload: dict[str, Any],
    ) -> CheckpointRecord:
        ts = iso_cst()
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO task_checkpoints (task_id, step, status, payload_json, updated_at_cst)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(task_id, step) DO UPDATE SET
                    status = excluded.status,
                    payload_json = excluded.payload_json,
                    updated_at_cst = excluded.updated_at_cst
                """,
                (task_id, step, status, encoded, ts),
            )
        return CheckpointRecord(
            task_id=task_id,
            step=step,
            status=status,
            payload=payload,
            updated_at_cst=ts,
        )

    def latest_checkpoint(self, task_id: str) -> CheckpointRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT task_id, step, status, payload_json, updated_at_cst
                FROM task_checkpoints
                WHERE task_id = ?
                ORDER BY step DESC
                LIMIT 1
                """,
                (task_id,),
            ).fetchone()
        if row is None:
            return None
        return CheckpointRecord(
            task_id=row["task_id"],
            step=int(row["step"]),
            status=row["status"],
            payload=json.loads(row["payload_json"]),
            updated_at_cst=row["updated_at_cst"],
        )

    def list_checkpoints(self, task_id: str) -> list[CheckpointRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT task_id, step, status, payload_json, updated_at_cst
                FROM task_checkpoints
                WHERE task_id = ?
                ORDER BY step ASC
                """,
                (task_id,),
            ).fetchall()
        return [
            CheckpointRecord(
                task_id=r["task_id"],
                step=int(r["step"]),
                status=r["status"],
                payload=json.loads(r["payload_json"]),
                updated_at_cst=r["updated_at_cst"],
            )
            for r in rows
        ]

    def get_idempotent_result(self, idem_key: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT result_json FROM idempotency_keys WHERE idem_key = ?",
                (idem_key,),
            ).fetchone()
        if row is None:
            return None
        return json.loads(row["result_json"])

    def record_idempotent_result(
        self,
        idem_key: str,
        task_id: str,
        action: str,
        result: dict[str, Any],
    ) -> bool:
        ts = iso_cst()
        encoded = json.dumps(result, ensure_ascii=False, sort_keys=True)
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO idempotency_keys (idem_key, task_id, action, result_json, created_at_cst)
                VALUES (?, ?, ?, ?, ?)
                """,
                (idem_key, task_id, action, encoded, ts),
            )
            return cur.rowcount == 1
