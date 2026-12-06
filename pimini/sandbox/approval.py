from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import shlex
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pimini.sandbox.policy import PathContainmentError, canonical_path, is_subpath, resolve_contained_path
from pimini.timeutil import iso_cst


@dataclass(frozen=True)
class RiskAssessment:
    allowed: bool
    risk_category: str
    reason: str


@dataclass(frozen=True)
class ApprovalItem:
    approval_id: str
    task_id: str
    action_type: str
    risk_category: str
    summary: str
    payload: dict[str, Any]
    unified_diff: str
    plan_sha256: str
    idempotency_key: str
    status: str
    created_at_cst: str
    decided_at_cst: str | None
    hmac_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "approval_id": self.approval_id,
            "task_id": self.task_id,
            "action_type": self.action_type,
            "risk_category": self.risk_category,
            "summary": self.summary,
            "payload": self.payload,
            "unified_diff": self.unified_diff,
            "plan_sha256": self.plan_sha256,
            "idempotency_key": self.idempotency_key,
            "status": self.status,
            "created_at_cst": self.created_at_cst,
            "decided_at_cst": self.decided_at_cst,
            "hmac_sha256": self.hmac_sha256,
        }


_DESTRUCTIVE_BINS = {
    "rm",
    "rmdir",
    "unlink",
    "shred",
    "srm",
    "mv",
    "truncate",
    "dd",
    "mkfs",
    "diskutil",
    "kill",
    "killall",
    "pkill",
}

_PRIV_BINS = {
    "sudo",
    "su",
    "doas",
    "chmod",
    "chown",
    "chgrp",
    "chflags",
    "xattr",
    "crontab",
    "launchctl",
    "systemctl",
    "service",
    "dscl",
}

_NETWORK_BINS = {
    "curl",
    "wget",
    "nc",
    "ncat",
    "netcat",
    "socat",
    "ssh",
    "scp",
    "sftp",
    "rsync",
    "ftp",
    "telnet",
    "sendmail",
    "mail",
    "mailx",
    "msmtp",
    "mutt",
    "osascript",
    "dig",
    "nslookup",
    "host",
    "ping",
    "whois",
    "open",
    "pbcopy",
}

_INTERPRETER_OR_SHELL_BINS = {
    "sh",
    "bash",
    "zsh",
    "dash",
    "ksh",
    "fish",
    "csh",
    "tcsh",
    "python",
    "python2",
    "python3",
    "node",
    "deno",
    "bun",
    "perl",
    "ruby",
    "php",
    "lua",
    "rscript",
    "make",
    "cmake",
    "npm",
    "npx",
    "uv",
    "pip",
    "pip3",
    "cargo",
    "go",
    "swift",
    "expect",
    "xargs",
    "env",
    "eval",
    "exec",
    "source",
    ".",
}

# Explicit read-only inspection allowlist: opaque scripts and unknown binaries default-deny to approval.
_SAFE_READONLY_BINS = {
    "ls",
    "cat",
    "head",
    "tail",
    "wc",
    "grep",
    "egrep",
    "fgrep",
    "rg",
    "ag",
    "find",
    "stat",
    "file",
    "sort",
    "uniq",
    "cut",
    "tr",
    "nl",
    "diff",
    "cmp",
    "pwd",
    "echo",
    "printf",
    "basename",
    "dirname",
    "realpath",
    "readlink",
    "sha256sum",
    "shasum",
    "md5",
    "md5sum",
    "cksum",
    "du",
    "tree",
    "jq",
    "awk",
    "sed",
    "test",
    "[",
    "true",
    "false",
    "date",
    "cal",
    "column",
    "rev",
    "fold",
    "fmt",
    "strings",
    "hexdump",
    "xxd",
}

_SAFE_GIT_SUBCOMMANDS = frozenset({"status", "log", "diff", "show", "ls-files", "rev-parse"})
_SAFE_SYS_BIN_DIRS = frozenset({"/bin", "/usr/bin", "/sbin", "/usr/sbin"})

_SENSITIVE_PATH_PATTERNS = (
    re.compile(r"(^|/)\.ssh(/|$)"),
    re.compile(r"(^|/)\.gnupg(/|$)"),
    re.compile(r"(^|/)\.aws(/|$)"),
    re.compile(r"(^|/)\.kube(/|$)"),
    re.compile(r"(^|/)\.config(/|$)"),
    re.compile(r"(^|/)\.(bashrc|zshrc|profile|bash_profile|zprofile|gitconfig|netrc|npmrc|pypirc|env(\..+)?)$"),
    re.compile(r"(^|/)Launch(Agents|Daemons)(/|$)"),
    re.compile(r"(^|/)(etc|private/etc|System|Library/LaunchAgents|Library/LaunchDaemons)(/|$)"),
    re.compile(r"(^|/)cron(tab|\.d|\.daily|\.hourly)?(/|$)"),
    re.compile(r"\.(pem|key|p12|pfx|kdbx)$", re.IGNORECASE),
)

_PIPE_OR_ENCODED_EXEC = (
    re.compile(r"\bbase64\s+(-d|--decode|-D)\b"),
    re.compile(r"\bxxd\s+-r\b"),
    re.compile(r"\bfind\b[^|;\n]*\s(-delete|-exec|-execdir|-ok|-okdir|-fprint0?|-fprintf)\b"),
    re.compile(r"\b(os\.remove|os\.unlink|shutil\.rmtree|Path\([^)]*\)\.unlink|socket\.|urllib\.|http\.client|requests\.|smtplib|subprocess\.|fetch\()"),
)

_AWK_UNSAFE_RE = re.compile(r"(?i)(\bsystem\s*\(|\bgetline\b|[>]{1,2}\s*\"|\|\s*\")")
_SED_UNSAFE_RE = re.compile(r"(?:^|[;\s/])[gip0-9]*[wW]\s+\S|(?:^|[;\s/])[gip0-9]*e(?:\s|;|$)")


def _split_shell_segments(cmd: str) -> tuple[list[str] | None, str | None, bool]:
    """Quote-aware POSIX shell splitter that ignores operators inside quotes (e.g. grep 'a\\|b')."""
    segments: list[str] = []
    buf: list[str] = []
    in_single = False
    in_double = False
    has_subst = False
    i = 0
    n = len(cmd)

    while i < n:
        ch = cmd[i]
        if in_single:
            buf.append(ch)
            if ch == "'":
                in_single = False
            i += 1
            continue

        if in_double:
            if ch == "\\" and i + 1 < n:
                buf.append(ch)
                buf.append(cmd[i + 1])
                i += 2
                continue
            if ch == "$" and i + 1 < n and cmd[i + 1] == "(":
                has_subst = True
            elif ch == "`":
                has_subst = True
            elif ch == '"':
                in_double = False
            buf.append(ch)
            i += 1
            continue

        # Outside quotes.
        if ch == "\\" and i + 1 < n:
            buf.append(ch)
            buf.append(cmd[i + 1])
            i += 2
            continue
        if ch == "'":
            in_single = True
            buf.append(ch)
            i += 1
            continue
        if ch == '"':
            in_double = True
            buf.append(ch)
            i += 1
            continue
        if ch == "$" and i + 1 < n and cmd[i + 1] == "(":
            has_subst = True
        if ch == "`":
            has_subst = True

        # Check unquoted control operators: &&, ||, |, ;, newline.
        if ch in {";", "\n"}:
            seg = "".join(buf).strip()
            if seg:
                segments.append(seg)
            buf = []
            i += 1
            continue
        if ch == "|" and i + 1 < n and cmd[i + 1] == "|":
            seg = "".join(buf).strip()
            if seg:
                segments.append(seg)
            buf = []
            i += 2
            continue
        if ch == "|":
            seg = "".join(buf).strip()
            if seg:
                segments.append(seg)
            buf = []
            i += 1
            continue
        if ch == "&" and i + 1 < n and cmd[i + 1] == "&":
            seg = "".join(buf).strip()
            if seg:
                segments.append(seg)
            buf = []
            i += 2
            continue

        # Check unquoted output redirections: [fd]>, [fd]>>, <>.
        if ch == ">" or (ch == "<" and i + 1 < n and cmd[i + 1] == ">"):
            # Strip trailing fd digit from buf if attached (e.g., 2>/dev/null).
            fd_prefix = ""
            while buf and buf[-1].isdigit():
                fd_prefix = buf.pop() + fd_prefix
            op_len = 2 if (i + 1 < n and cmd[i : i + 2] in {">>", "<>"}) else 1
            j = i + op_len
            while j < n and cmd[j] in {" ", "\t"}:
                j += 1
            t_start = j
            while j < n and cmd[j] not in {" ", "\t", ";", "|", "&", "\n"}:
                j += 1
            target = cmd[t_start:j].strip("'\"")
            if target not in {"/dev/null", "&1", "&2"}:
                return None, f"shell redirection writes to {target or '(empty)'}", has_subst
            # Benign sink/dup redirect (e.g. 2>/dev/null, 2>&1) stripped so arg scan stays clean.
            i = j
            continue

        buf.append(ch)
        i += 1

    if in_single or in_double:
        return None, "unparseable_shell", has_subst
    tail = "".join(buf).strip()
    if tail:
        segments.append(tail)
    return segments, None, has_subst


def is_sensitive_path(path_str: str) -> bool:
    normalized = path_str.replace("\\", "/")
    if normalized.startswith("~/") or "$HOME" in normalized or "${HOME}" in normalized:
        return True
    return any(pat.search(normalized) for pat in _SENSITIVE_PATH_PATTERNS)


def classify_path_mutation(path_str: str, workspace_dir: Path | str, operation: str = "write") -> RiskAssessment:
    if is_sensitive_path(path_str):
        return RiskAssessment(False, "sensitive_path_mutation", f"{operation} targets sensitive path: {path_str}")
    base = Path(path_str).name
    if base.startswith("."):
        return RiskAssessment(False, "dotfile_mutation", f"{operation} targets dotfile: {path_str}")
    try:
        resolved = resolve_contained_path(workspace_dir, path_str)
    except PathContainmentError as exc:
        return RiskAssessment(False, "workspace_escape", str(exc))
    if is_sensitive_path(str(resolved)):
        return RiskAssessment(False, "sensitive_path_mutation", f"resolved path is sensitive: {resolved}")
    return RiskAssessment(True, "safe_staged_write", "contained inside workspace staging")


def classify_bash_command(command: str, workspace_dir: Path | str) -> RiskAssessment:
    cmd = command.strip()
    if not cmd:
        return RiskAssessment(False, "empty_command", "empty shell command")

    segments, parse_err, has_subst = _split_shell_segments(cmd)
    if parse_err is not None or segments is None:
        if parse_err == "unparseable_shell":
            return RiskAssessment(False, "unparseable_shell", "malformed shell quoting requires human review")
        return RiskAssessment(False, "shell_file_redirection", parse_err or "blocked shell redirection")

    if has_subst:
        return RiskAssessment(False, "subshell_dangerous_cmd", "command substitution ($() / backticks) requires approval")

    if any(pat.search(cmd) for pat in _PIPE_OR_ENCODED_EXEC):
        return RiskAssessment(False, "obfuscated_or_mutating_exec", f"blocked shell pattern in command: {cmd[:120]}")

    ws_real = canonical_path(workspace_dir)
    for seg in segments:
        try:
            tokens = shlex.split(seg)
        except ValueError:
            return RiskAssessment(False, "unparseable_shell", "malformed shell quoting requires human review")
        if not tokens:
            continue
        idx = 0
        while idx < len(tokens) and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", tokens[idx]):
            idx += 1
        if idx >= len(tokens):
            continue

        raw_head = tokens[idx]
        head = os.path.basename(raw_head)
        head_lower = head.lower()

        if head in _DESTRUCTIVE_BINS:
            return RiskAssessment(False, "destructive_file_op", f"destructive command '{head}' requires approval")
        if head in _PRIV_BINS:
            return RiskAssessment(False, "privilege_or_persistence_op", f"privileged/system command '{head}' requires approval")
        if head in _NETWORK_BINS:
            return RiskAssessment(False, "external_network_or_messaging", f"network/messaging command '{head}' requires approval")
        if head in {"tee", "cp", "install", "ln", "touch", "mkdir"}:
            return RiskAssessment(False, "direct_workspace_mutation", f"mutating command '{head}' requires staging/approval")
        if head_lower in _INTERPRETER_OR_SHELL_BINS or re.match(r"^python[0-9.]*$", head_lower):
            return RiskAssessment(
                False,
                "opaque_script_or_interpreter_exec",
                f"shell/interpreter command '{raw_head}' cannot be statically verified as read-only",
            )
        if "/" in raw_head:
            parent_dir = os.path.dirname(raw_head)
            if parent_dir not in _SAFE_SYS_BIN_DIRS or head not in _SAFE_READONLY_BINS:
                return RiskAssessment(
                    False,
                    "opaque_script_or_interpreter_exec",
                    f"direct script or non-system executable '{raw_head}' requires approval",
                )

        args_after_head = tokens[idx + 1 :]
        if head == "git":
            subcmd = next((t for t in args_after_head if not t.startswith("-")), "")
            if "-c" in args_after_head or subcmd not in _SAFE_GIT_SUBCOMMANDS:
                return RiskAssessment(False, "direct_workspace_mutation", f"git subcommand '{subcmd}' requires approval")
        elif head not in _SAFE_READONLY_BINS:
            return RiskAssessment(
                False,
                "opaque_script_or_interpreter_exec",
                f"command '{raw_head}' is not in read-only allowlist and requires approval",
            )

        if head == "sed":
            for t in args_after_head:
                if t == "-i" or t.startswith("-i") or t == "--in-place":
                    return RiskAssessment(False, "obfuscated_or_mutating_exec", "in-place sed -i requires approval")
                if not t.startswith("-") and _SED_UNSAFE_RE.search(t):
                    return RiskAssessment(False, "obfuscated_or_mutating_exec", "sed write/exec command requires approval")
        if head == "awk":
            for t in args_after_head:
                if not t.startswith("-") and _AWK_UNSAFE_RE.search(t):
                    return RiskAssessment(False, "obfuscated_or_mutating_exec", "awk system/file-write expression requires approval")

        is_search_cmd = head in {"grep", "egrep", "fgrep", "rg", "ag"}
        seen_search_pattern = False
        skip_next_opt_val = False
        for tok in args_after_head:
            if skip_next_opt_val:
                skip_next_opt_val = False
                continue
            if tok.startswith("-"):
                if is_search_cmd:
                    # -f / --file reads patterns from disk and must NEVER bypass path checks.
                    if tok == "-f" or tok == "--file":
                        seen_search_pattern = True
                        continue
                    if tok.startswith("--file=") or tok.startswith("--exclude-from="):
                        seen_search_pattern = True
                        tok = tok.split("=", 1)[1]
                    elif tok.startswith("-f") and len(tok) > 2:
                        seen_search_pattern = True
                        tok = tok[2:]
                    elif tok in {"-e", "-m", "-A", "-B", "-C", "--include", "--exclude"}:
                        if tok == "-e":
                            seen_search_pattern = True
                        skip_next_opt_val = True
                        continue
                    else:
                        continue
                else:
                    continue
            # Do not treat a bare grep search regex (without path separators) as a filesystem path.
            if is_search_cmd and not seen_search_pattern:
                seen_search_pattern = True
                if "/" not in tok and "~" not in tok and "$HOME" not in tok:
                    continue
            if is_sensitive_path(tok):
                return RiskAssessment(False, "sensitive_path_access", f"command references sensitive path: {tok}")
            if ".." in Path(tok).parts:
                try:
                    resolve_contained_path(ws_real, tok)
                except PathContainmentError:
                    return RiskAssessment(False, "workspace_escape", f"path traversal outside workspace: {tok}")
            if tok.startswith("/") and not tok.startswith("/dev/null"):
                tok_real = canonical_path(tok)
                if not is_subpath(tok_real, ws_real):
                    return RiskAssessment(False, "outside_workspace_path", f"absolute path outside workspace: {tok}")

    return RiskAssessment(True, "safe_readonly_cmd", "read-only workspace command")


class ApprovalGate:
    """Deterministic host-side approval queue backed by SQLite WAL + HMAC-SHA256 integrity."""

    def __init__(self, state_dir: Path | str) -> None:
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.state_dir / "approvals.db"
        self._key_path = self.state_dir / ".approval_hmac.key"
        self._secret = self._load_or_create_key()
        self._init_db()

    def _load_or_create_key(self) -> bytes:
        if self._key_path.exists():
            return self._key_path.read_bytes()
        key = secrets.token_bytes(32)
        self._key_path.write_bytes(key)
        os.chmod(self._key_path, 0o600)
        return key

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=FULL;")
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS approvals (
                    approval_id TEXT PRIMARY KEY,
                    task_id TEXT NOT NULL,
                    action_type TEXT NOT NULL,
                    risk_category TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    unified_diff TEXT NOT NULL,
                    plan_sha256 TEXT NOT NULL,
                    idempotency_key TEXT NOT NULL UNIQUE,
                    status TEXT NOT NULL,
                    created_at_cst TEXT NOT NULL,
                    decided_at_cst TEXT,
                    hmac_sha256 TEXT NOT NULL
                )
                """
            )

    def _sign_fields(
        self,
        approval_id: str,
        task_id: str,
        action_type: str,
        risk_category: str,
        plan_sha256: str,
        idempotency_key: str,
    ) -> str:
        msg = f"{approval_id}|{task_id}|{action_type}|{risk_category}|{plan_sha256}|{idempotency_key}".encode("utf-8")
        return hmac.new(self._secret, msg, hashlib.sha256).hexdigest()

    @staticmethod
    def compute_plan_sha256(action_type: str, payload: dict[str, Any], unified_diff: str = "") -> str:
        canonical = json.dumps(
            {"action_type": action_type, "payload": payload, "unified_diff": unified_diff},
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    def verify_hmac(self, item: ApprovalItem) -> bool:
        expected = self._sign_fields(
            item.approval_id,
            item.task_id,
            item.action_type,
            item.risk_category,
            item.plan_sha256,
            item.idempotency_key,
        )
        return hmac.compare_digest(expected, item.hmac_sha256)

    def _row_to_item(self, row: sqlite3.Row) -> ApprovalItem:
        return ApprovalItem(
            approval_id=row["approval_id"],
            task_id=row["task_id"],
            action_type=row["action_type"],
            risk_category=row["risk_category"],
            summary=row["summary"],
            payload=json.loads(row["payload_json"]),
            unified_diff=row["unified_diff"],
            plan_sha256=row["plan_sha256"],
            idempotency_key=row["idempotency_key"],
            status=row["status"],
            created_at_cst=row["created_at_cst"],
            decided_at_cst=row["decided_at_cst"],
            hmac_sha256=row["hmac_sha256"],
        )

    def request_approval(
        self,
        *,
        task_id: str,
        action_type: str,
        risk_category: str,
        summary: str,
        payload: dict[str, Any],
        unified_diff: str = "",
        idempotency_key: str | None = None,
    ) -> ApprovalItem:
        plan_sha = self.compute_plan_sha256(action_type, payload, unified_diff)
        idem = idempotency_key or hashlib.sha256(f"{task_id}|{plan_sha}".encode("utf-8")).hexdigest()

        with self._connect() as conn:
            existing = conn.execute(
                "SELECT * FROM approvals WHERE idempotency_key = ?",
                (idem,),
            ).fetchone()
            if existing is not None:
                return self._row_to_item(existing)

            approval_id = f"apr_{secrets.token_hex(6)}"
            ts = iso_cst()
            sig = self._sign_fields(approval_id, task_id, action_type, risk_category, plan_sha, idem)
            conn.execute(
                """
                INSERT INTO approvals (
                    approval_id, task_id, action_type, risk_category, summary,
                    payload_json, unified_diff, plan_sha256, idempotency_key,
                    status, created_at_cst, decided_at_cst, hmac_sha256
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)
                """,
                (
                    approval_id,
                    task_id,
                    action_type,
                    risk_category,
                    summary,
                    json.dumps(payload, ensure_ascii=False, sort_keys=True),
                    unified_diff,
                    plan_sha,
                    idem,
                    "PENDING_APPROVAL",
                    ts,
                    sig,
                ),
            )
            row = conn.execute("SELECT * FROM approvals WHERE approval_id = ?", (approval_id,)).fetchone()
        return self._row_to_item(row)

    def get(self, approval_id: str) -> ApprovalItem | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM approvals WHERE approval_id = ?", (approval_id,)).fetchone()
        return self._row_to_item(row) if row is not None else None

    def list_items(self, status: str | None = None, task_id: str | None = None) -> list[ApprovalItem]:
        clauses: list[str] = []
        params: list[Any] = []
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        if task_id is not None:
            clauses.append("task_id = ?")
            params.append(task_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as conn:
            rows = conn.execute(f"SELECT * FROM approvals {where} ORDER BY created_at_cst ASC", params).fetchall()
        return [self._row_to_item(r) for r in rows]

    def approve(self, approval_id: str, hash_prefix: str) -> ApprovalItem:
        prefix = hash_prefix.strip().lower()
        if len(prefix) < 6:
            raise ValueError("hash prefix must be at least 6 hex characters")
        item = self.get(approval_id)
        if item is None:
            raise KeyError(f"approval not found: {approval_id}")
        if not self.verify_hmac(item):
            raise ValueError(f"approval record integrity check failed: {approval_id}")
        if item.status != "PENDING_APPROVAL":
            raise ValueError(f"approval {approval_id} is not pending (status={item.status})")
        if not item.plan_sha256.lower().startswith(prefix):
            raise ValueError("plan SHA-256 prefix mismatch; refusing approval")
        decided = iso_cst()
        with self._connect() as conn:
            conn.execute(
                "UPDATE approvals SET status = 'APPROVED', decided_at_cst = ? WHERE approval_id = ?",
                (decided, approval_id),
            )
            row = conn.execute("SELECT * FROM approvals WHERE approval_id = ?", (approval_id,)).fetchone()
        return self._row_to_item(row)

    def reject(self, approval_id: str) -> ApprovalItem:
        item = self.get(approval_id)
        if item is None:
            raise KeyError(f"approval not found: {approval_id}")
        if item.status != "PENDING_APPROVAL":
            raise ValueError(f"approval {approval_id} is not pending (status={item.status})")
        decided = iso_cst()
        with self._connect() as conn:
            conn.execute(
                "UPDATE approvals SET status = 'REJECTED', decided_at_cst = ? WHERE approval_id = ?",
                (decided, approval_id),
            )
            row = conn.execute("SELECT * FROM approvals WHERE approval_id = ?", (approval_id,)).fetchone()
        return self._row_to_item(row)
