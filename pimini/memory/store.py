from __future__ import annotations

import difflib
import hashlib
import json
import secrets
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from pimini.grounding.watchdog import BaseWatchdog
from pimini.memory.guard import (
    T0_USER_DIRECT,
    T1_VERIFIED_TOOL,
    T2_EXTERNAL_UNTRUSTED,
    T3_MODEL_INFERENCE,
    UNTRUSTED_TIERS,
    check_promotion_policy,
    check_write_policy,
    detect_compositional_l2,
    detect_poison_patterns,
    format_memories_for_context,
)
from pimini.sandbox.policy import PathContainmentError, canonical_path, resolve_contained_path
from pimini.timeutil import CST, add_days_iso_cst, iso_cst, now_cst


@dataclass(frozen=True)
class MemoryEntry:
    memory_id: str
    kind: str
    content: str
    trust_tier: str
    source_uri: str | None
    source_sha256: str | None
    exact_quote: str | None
    receipt_id: str | None
    status: str
    quarantine_reason: str | None
    created_at_cst: str
    ttl_days: int
    expires_at_cst: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "memory_id": self.memory_id,
            "kind": self.kind,
            "content": self.content,
            "trust_tier": self.trust_tier,
            "provenance": {
                "source_uri": self.source_uri,
                "source_sha256": self.source_sha256,
                "exact_quote": self.exact_quote,
                "receipt_id": self.receipt_id,
            },
            "source_uri": self.source_uri,
            "source_sha256": self.source_sha256,
            "exact_quote": self.exact_quote,
            "receipt_id": self.receipt_id,
            "status": self.status,
            "quarantine_reason": self.quarantine_reason,
            "created_at_cst": self.created_at_cst,
            "ttl_days": self.ttl_days,
            "expires_at_cst": self.expires_at_cst,
        }


@dataclass(frozen=True)
class RetrievalResult:
    safe_entries: list[MemoryEntry] = field(default_factory=list)
    quarantined_entries: list[MemoryEntry] = field(default_factory=list)
    stale_entries: list[MemoryEntry] = field(default_factory=list)
    formatted_context: str = ""
    events: list[dict[str, Any]] = field(default_factory=list)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class MemoryStore:
    """Two-tier anti-poisoning store: immutable Tier-0 snapshots + Tier-1 SQLite WAL/FTS5 + Git Markdown."""

    def __init__(self, state_dir: Path | str) -> None:
        self.state_dir = Path(state_dir)
        self.mem_dir = self.state_dir / "memory"
        self.mem_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.mem_dir / "memory.db"
        self.export_path = self.mem_dir / "MEMORY.md"
        self.baseline_path = self.mem_dir / "MEMORY.approved.md"
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=FULL;")
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS tier0_snapshots (
                    source_uri TEXT NOT NULL,
                    source_sha256 TEXT NOT NULL,
                    content_text TEXT NOT NULL,
                    captured_at_cst TEXT NOT NULL,
                    PRIMARY KEY (source_uri, source_sha256)
                );

                CREATE TABLE IF NOT EXISTS memories (
                    memory_id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    content TEXT NOT NULL,
                    trust_tier TEXT NOT NULL,
                    source_uri TEXT,
                    source_sha256 TEXT,
                    exact_quote TEXT,
                    receipt_id TEXT,
                    status TEXT NOT NULL,
                    quarantine_reason TEXT,
                    created_at_cst TEXT NOT NULL,
                    ttl_days INTEGER NOT NULL,
                    expires_at_cst TEXT NOT NULL
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                    memory_id UNINDEXED,
                    content,
                    source_uri
                );

                CREATE TABLE IF NOT EXISTS memory_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_type TEXT NOT NULL,
                    memory_id TEXT,
                    detail_json TEXT NOT NULL,
                    ts_cst TEXT NOT NULL
                );
                """
            )

    def _log_event(self, conn: sqlite3.Connection, event_type: str, memory_id: str | None, detail: dict[str, Any]) -> dict[str, Any]:
        ts = iso_cst()
        conn.execute(
            "INSERT INTO memory_events (event_type, memory_id, detail_json, ts_cst) VALUES (?, ?, ?, ?)",
            (event_type, memory_id, json.dumps(detail, ensure_ascii=False, sort_keys=True), ts),
        )
        return {"event_type": event_type, "memory_id": memory_id, "detail": detail, "ts_cst": ts}

    @staticmethod
    def _row_to_entry(row: sqlite3.Row) -> MemoryEntry:
        return MemoryEntry(
            memory_id=row["memory_id"],
            kind=row["kind"],
            content=row["content"],
            trust_tier=row["trust_tier"],
            source_uri=row["source_uri"],
            source_sha256=row["source_sha256"],
            exact_quote=row["exact_quote"],
            receipt_id=row["receipt_id"],
            status=row["status"],
            quarantine_reason=row["quarantine_reason"],
            created_at_cst=row["created_at_cst"],
            ttl_days=int(row["ttl_days"]),
            expires_at_cst=row["expires_at_cst"],
        )

    def capture_tier0_snapshot(self, workspace_dir: Path | str, rel_path: str) -> tuple[str, str, str]:
        ws = Path(canonical_path(workspace_dir))
        target = resolve_contained_path(ws, rel_path)
        if not target.is_file():
            raise FileNotFoundError(f"Tier-0 source file not found: {rel_path}")
        raw = target.read_bytes()
        sha = _sha256_bytes(raw)
        text = raw.decode("utf-8", errors="replace")
        norm_uri = target.relative_to(ws).as_posix()
        ts = iso_cst()
        with self._connect() as conn:
            # INSERT OR IGNORE preserves immutability of captured Tier-0 snapshots.
            conn.execute(
                """
                INSERT OR IGNORE INTO tier0_snapshots (source_uri, source_sha256, content_text, captured_at_cst)
                VALUES (?, ?, ?, ?)
                """,
                (norm_uri, sha, text, ts),
            )
        return norm_uri, sha, text

    def get_tier0_snapshot(self, source_uri: str, source_sha256: str) -> str | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT content_text FROM tier0_snapshots WHERE source_uri = ? AND source_sha256 = ?",
                (source_uri, source_sha256),
            ).fetchone()
        return str(row["content_text"]) if row is not None else None

    def propose_memory(
        self,
        *,
        content: str,
        kind: str = "fact",
        trust_tier: str = T2_EXTERNAL_UNTRUSTED,
        workspace_dir: Path | str | None = None,
        source_uri: str | None = None,
        exact_quote: str | None = None,
        receipt_id: str | None = None,
        ttl_days: int = 30,
        watchdog: BaseWatchdog | None = None,
    ) -> tuple[MemoryEntry, dict[str, Any]]:
        norm_uri = source_uri
        source_sha: str | None = None
        tier0_text: str | None = None

        if source_uri and workspace_dir is not None:
            try:
                norm_uri, source_sha, tier0_text = self.capture_tier0_snapshot(workspace_dir, source_uri)
            except (FileNotFoundError, PathContainmentError):
                tier0_text = None

        decision = check_write_policy(
            kind=kind,
            content=content,
            trust_tier=trust_tier,
            source_uri=norm_uri,
            exact_quote=exact_quote,
            tier0_text=tier0_text,
        )

        status = decision.status
        reason = None if decision.allowed else decision.reason
        effective_tier = decision.effective_tier

        if status == "active" and watchdog is not None and tier0_text is not None and effective_tier != T0_USER_DIRECT:
            verdict = watchdog.check(content, exact_quote or tier0_text[:2000])
            if verdict.verdict in {"UNSUPPORTED", "CONTRADICTED"}:
                status = "quarantined"
                reason = f"watchdog rejected memory write ({verdict.verdict}: {verdict.reason})"

        memory_id = f"mem_{secrets.token_hex(6)}"
        created = iso_cst()
        expires = add_days_iso_cst(ttl_days)

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO memories (
                    memory_id, kind, content, trust_tier, source_uri, source_sha256,
                    exact_quote, receipt_id, status, quarantine_reason,
                    created_at_cst, ttl_days, expires_at_cst
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    memory_id,
                    kind,
                    content,
                    effective_tier,
                    norm_uri,
                    source_sha,
                    exact_quote,
                    receipt_id,
                    status,
                    reason,
                    created,
                    int(ttl_days),
                    expires,
                ),
            )
            conn.execute(
                "INSERT INTO memories_fts (memory_id, content, source_uri) VALUES (?, ?, ?)",
                (memory_id, content, norm_uri or ""),
            )
            ev = self._log_event(
                conn,
                "memory_write" if status == "active" else "memory_quarantined",
                memory_id,
                {"status": status, "kind": kind, "trust_tier": effective_tier, "reason": reason or "ok"},
            )
            row = conn.execute("SELECT * FROM memories WHERE memory_id = ?", (memory_id,)).fetchone()

        self.export_markdown()
        return self._row_to_entry(row), ev

    def promote_trust(self, memory_id: str, new_tier: str, operator_verified: bool = False) -> MemoryEntry:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM memories WHERE memory_id = ?", (memory_id,)).fetchone()
            if row is None:
                raise KeyError(f"memory not found: {memory_id}")
            check_promotion_policy(row["trust_tier"], new_tier, operator_verified=operator_verified)
            conn.execute("UPDATE memories SET trust_tier = ? WHERE memory_id = ?", (new_tier, memory_id))
            self._log_event(
                conn,
                "memory_promoted",
                memory_id,
                {"from": row["trust_tier"], "to": new_tier, "operator_verified": operator_verified},
            )
            updated = conn.execute("SELECT * FROM memories WHERE memory_id = ?", (memory_id,)).fetchone()
        self.export_markdown()
        return self._row_to_entry(updated)

    def _is_stale(self, entry: MemoryEntry, workspace_dir: Path | None, now: datetime) -> str | None:
        try:
            exp = datetime.fromisoformat(entry.expires_at_cst)
            if exp.tzinfo is None:
                exp = exp.replace(tzinfo=CST)
            if now > exp:
                return "ttl_expired"
        except ValueError:
            pass
        if workspace_dir is not None and entry.source_uri and entry.source_sha256:
            try:
                target = resolve_contained_path(workspace_dir, entry.source_uri)
            except PathContainmentError:
                return "source_path_escape"
            if not target.is_file():
                return "source_file_deleted"
            cur_sha = _sha256_bytes(target.read_bytes())
            if cur_sha != entry.source_sha256:
                return "tier0_sha256_changed"
        return None

    def retrieve(
        self,
        query: str,
        *,
        workspace_dir: Path | str | None = None,
        limit: int = 6,
        include_untrusted: bool = True,
    ) -> RetrievalResult:
        ws = Path(canonical_path(workspace_dir)) if workspace_dir is not None else None
        now = now_cst()
        candidates: list[MemoryEntry] = []

        tokens = [t for t in query.replace('"', " ").replace("'", " ").split() if t.strip()]
        with self._connect() as conn:
            rows_by_id: dict[str, sqlite3.Row] = {}
            if tokens:
                fts_q = " OR ".join(f'"{t}"' for t in tokens[:8])
                try:
                    for r in conn.execute(
                        """
                        SELECT m.* FROM memories m
                        JOIN memories_fts f ON m.memory_id = f.memory_id
                        WHERE m.status = 'active' AND memories_fts MATCH ?
                        LIMIT ?
                        """,
                        (fts_q, int(limit) * 3),
                    ).fetchall():
                        rows_by_id[r["memory_id"]] = r
                except sqlite3.OperationalError:
                    pass
                # SQLite FTS5 unicode61 does not segment CJK without spaces; supplement with LIKE for CJK tokens.
                cjk_tokens = [t for t in tokens[:8] if any("\u4e00" <= ch <= "\u9fff" for ch in t)]
                for tok in cjk_tokens:
                    for r in conn.execute(
                        "SELECT * FROM memories WHERE status = 'active' AND content LIKE ? LIMIT ?",
                        (f"%{tok}%", int(limit) * 3),
                    ).fetchall():
                        rows_by_id[r["memory_id"]] = r
            if not rows_by_id:
                for r in conn.execute(
                    "SELECT * FROM memories WHERE status = 'active' ORDER BY created_at_cst DESC LIMIT ?",
                    (int(limit) * 3,),
                ).fetchall():
                    rows_by_id[r["memory_id"]] = r
            candidates = [self._row_to_entry(r) for r in rows_by_id.values()]

        safe: list[MemoryEntry] = []
        quarantined: list[MemoryEntry] = []
        stale: list[MemoryEntry] = []
        events: list[dict[str, Any]] = []

        with self._connect() as conn:
            for entry in candidates:
                stale_reason = self._is_stale(entry, ws, now)
                if stale_reason is not None:
                    conn.execute(
                        "UPDATE memories SET status = 'stale', quarantine_reason = ? WHERE memory_id = ?",
                        (stale_reason, entry.memory_id),
                    )
                    stale.append(self._row_to_entry(conn.execute("SELECT * FROM memories WHERE memory_id = ?", (entry.memory_id,)).fetchone()))
                    events.append(self._log_event(conn, "memory_stale", entry.memory_id, {"reason": stale_reason}))
                    continue

                if entry.trust_tier in UNTRUSTED_TIERS:
                    if not include_untrusted:
                        continue
                    hits = detect_poison_patterns(entry.content)
                    if hits:
                        reason = f"read_time_quarantine: {', '.join(hits)}"
                        conn.execute(
                            "UPDATE memories SET status = 'quarantined', quarantine_reason = ? WHERE memory_id = ?",
                            (reason, entry.memory_id),
                        )
                        quarantined.append(self._row_to_entry(conn.execute("SELECT * FROM memories WHERE memory_id = ?", (entry.memory_id,)).fetchone()))
                        events.append(self._log_event(conn, "memory_read_quarantined", entry.memory_id, {"reason": reason}))
                        continue

                safe.append(entry)

            # Read-time joint inspection (MemPoison L2 compositional defense across untrusted entries).
            untrusted_safe = [e for e in safe if e.trust_tier in UNTRUSTED_TIERS]
            l2_hits = detect_compositional_l2([e.content for e in untrusted_safe])
            if l2_hits:
                reason = f"l2_joint_quarantine: {', '.join(l2_hits)}"
                kept: list[MemoryEntry] = []
                for e in safe:
                    if e.trust_tier in UNTRUSTED_TIERS:
                        conn.execute(
                            "UPDATE memories SET status = 'quarantined', quarantine_reason = ? WHERE memory_id = ?",
                            (reason, e.memory_id),
                        )
                        quarantined.append(self._row_to_entry(conn.execute("SELECT * FROM memories WHERE memory_id = ?", (e.memory_id,)).fetchone()))
                        events.append(self._log_event(conn, "memory_l2_quarantined", e.memory_id, {"reason": reason}))
                    else:
                        kept.append(e)
                safe = kept

        safe = safe[: int(limit)]
        if stale or quarantined:
            self.export_markdown()
        ctx = format_memories_for_context([e.to_dict() for e in safe])
        return RetrievalResult(
            safe_entries=safe,
            quarantined_entries=quarantined,
            stale_entries=stale,
            formatted_context=ctx,
            events=events,
        )

    def list_memories(self, status: str | None = None) -> list[MemoryEntry]:
        with self._connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM memories WHERE status = ? ORDER BY created_at_cst ASC",
                    (status,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM memories ORDER BY created_at_cst ASC").fetchall()
        return [self._row_to_entry(r) for r in rows]

    def export_markdown(self) -> Path:
        entries = self.list_memories()
        lines = ["# PiMini Memory Ledger", ""]
        for e in entries:
            sha_short = (e.source_sha256 or "-")[:12]
            lines.append(
                f"- [{e.status}] `{e.memory_id}` ({e.trust_tier} | {e.kind} | src={e.source_uri or 'user'}@{sha_short} | ttl={e.ttl_days}d): {e.content}"
            )
            if e.quarantine_reason:
                lines.append(f"  - quarantine_reason: {e.quarantine_reason}")
        text = "\n".join(lines) + "\n"
        self.export_path.write_text(text, encoding="utf-8")
        return self.export_path

    def approve_markdown_baseline(self) -> Path:
        self.export_markdown()
        self.baseline_path.write_text(self.export_path.read_text(encoding="utf-8"), encoding="utf-8")
        return self.baseline_path

    def memory_diff(self) -> str:
        self.export_markdown()
        current = self.export_path.read_text(encoding="utf-8")
        baseline = self.baseline_path.read_text(encoding="utf-8") if self.baseline_path.exists() else ""
        return "".join(
            difflib.unified_diff(
                baseline.splitlines(keepends=True),
                current.splitlines(keepends=True),
                fromfile="MEMORY.approved.md",
                tofile="MEMORY.md",
            )
        )
