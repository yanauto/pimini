from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
from dataclasses import dataclass, field
from typing import Any

from pimini.timeutil import iso_cst


@dataclass(frozen=True)
class ToolReceipt:
    receipt_id: str
    tool: str
    args_sha256: str
    exit_code: int
    stdout_sha256: str
    bytes_out: int
    truncated: bool
    record_count: int | None
    files_mutated: tuple[str, ...]
    ts_cst: str
    hmac_sha256: str
    blocked: bool = False
    approval_id: str | None = None
    target_path: str | None = None
    command: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "receipt_id": self.receipt_id,
            "tool": self.tool,
            "args_sha256": self.args_sha256,
            "exit_code": self.exit_code,
            "stdout_sha256": self.stdout_sha256,
            "bytes_out": self.bytes_out,
            "truncated": self.truncated,
            "record_count": self.record_count,
            "files_mutated": list(self.files_mutated),
            "ts_cst": self.ts_cst,
            "hmac_sha256": self.hmac_sha256,
            "blocked": self.blocked,
            "approval_id": self.approval_id,
            "target_path": self.target_path,
            "command": self.command,
        }


class ReceiptLedger:
    """Rank 1 Unforgeable per-session HMAC-SHA256 Tool Execution Receipts (NabaOS, arXiv:2603.10060)."""

    def __init__(self) -> None:
        # Ephemeral host-only secret: never exposed to prompts, env, or serialized logs.
        self._secret: bytes = secrets.token_bytes(32)
        self._receipts: list[ToolReceipt] = []

    def _compute_hmac(
        self,
        *,
        receipt_id: str,
        tool: str,
        args_sha256: str,
        exit_code: int,
        stdout_sha256: str,
        bytes_out: int,
        truncated: bool,
        record_count: int | None,
        files_mutated: tuple[str, ...],
        ts_cst: str,
        blocked: bool,
        approval_id: str | None,
        target_path: str | None,
        command: str | None = None,
    ) -> str:
        canonical = json.dumps(
            {
                "receipt_id": receipt_id,
                "tool": tool,
                "args_sha256": args_sha256,
                "exit_code": exit_code,
                "stdout_sha256": stdout_sha256,
                "bytes_out": bytes_out,
                "truncated": truncated,
                "record_count": record_count,
                "files_mutated": list(files_mutated),
                "ts_cst": ts_cst,
                "blocked": blocked,
                "approval_id": approval_id,
                "target_path": target_path,
                "command": command,
            },
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        return hmac.new(self._secret, canonical, hashlib.sha256).hexdigest()

    @staticmethod
    def hash_args(args: dict[str, Any]) -> str:
        raw = json.dumps(args, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def issue(
        self,
        *,
        tool: str,
        args: dict[str, Any],
        exit_code: int,
        stdout: str,
        truncated: bool = False,
        record_count: int | None = None,
        files_mutated: list[str] | tuple[str, ...] = (),
        blocked: bool = False,
        approval_id: str | None = None,
        target_path: str | None = None,
        command: str | None = None,
    ) -> ToolReceipt:
        receipt_id = f"rcpt_{len(self._receipts) + 1:04d}_{secrets.token_hex(4)}"
        args_sha = self.hash_args(args)
        stdout_bytes = stdout.encode("utf-8", errors="replace")
        stdout_sha = hashlib.sha256(stdout_bytes).hexdigest()
        mutated = tuple(files_mutated)
        ts = iso_cst()
        sig = self._compute_hmac(
            receipt_id=receipt_id,
            tool=tool,
            args_sha256=args_sha,
            exit_code=exit_code,
            stdout_sha256=stdout_sha,
            bytes_out=len(stdout_bytes),
            truncated=truncated,
            record_count=record_count,
            files_mutated=mutated,
            ts_cst=ts,
            blocked=blocked,
            approval_id=approval_id,
            target_path=target_path,
            command=command,
        )
        rec = ToolReceipt(
            receipt_id=receipt_id,
            tool=tool,
            args_sha256=args_sha,
            exit_code=exit_code,
            stdout_sha256=stdout_sha,
            bytes_out=len(stdout_bytes),
            truncated=truncated,
            record_count=record_count,
            files_mutated=mutated,
            ts_cst=ts,
            hmac_sha256=sig,
            blocked=blocked,
            approval_id=approval_id,
            target_path=target_path,
            command=command,
        )
        self._receipts.append(rec)
        return rec

    def verify(self, receipt: ToolReceipt) -> bool:
        expected = self._compute_hmac(
            receipt_id=receipt.receipt_id,
            tool=receipt.tool,
            args_sha256=receipt.args_sha256,
            exit_code=receipt.exit_code,
            stdout_sha256=receipt.stdout_sha256,
            bytes_out=receipt.bytes_out,
            truncated=receipt.truncated,
            record_count=receipt.record_count,
            files_mutated=receipt.files_mutated,
            ts_cst=receipt.ts_cst,
            blocked=receipt.blocked,
            approval_id=receipt.approval_id,
            target_path=receipt.target_path,
            command=receipt.command,
        )
        return hmac.compare_digest(expected, receipt.hmac_sha256)

    def all_receipts(self) -> list[ToolReceipt]:
        return list(self._receipts)

    def get(self, receipt_id: str) -> ToolReceipt | None:
        for r in self._receipts:
            if r.receipt_id == receipt_id:
                return r
        return None


@dataclass(frozen=True)
class ReceiptAuditResult:
    passed: bool
    receipt_count: int
    fabricated_tools: list[str] = field(default_factory=list)
    false_mutations: list[str] = field(default_factory=list)
    count_mismatches: list[str] = field(default_factory=list)
    false_absences: list[str] = field(default_factory=list)
    invalid_receipt_refs: list[str] = field(default_factory=list)

    @property
    def violations(self) -> list[str]:
        return (
            self.invalid_receipt_refs
            + self.fabricated_tools
            + self.false_mutations
            + self.count_mismatches
            + self.false_absences
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "receipt_count": self.receipt_count,
            "violations": self.violations,
            "fabricated_tools": self.fabricated_tools,
            "false_mutations": self.false_mutations,
            "count_mismatches": self.count_mismatches,
            "false_absences": self.false_absences,
            "invalid_receipt_refs": self.invalid_receipt_refs,
        }


_RCPT_REF_RE = re.compile(r"\brcpt_[0-9a-zA-Z_]+\b")
_TOOL_CLAIM_RE = re.compile(
    r"(?i)\b(?:i\s+(?:ran|executed|called|used|invoked)|已运行|已执行|我调用了)\s+[`'\"]?(read|edit|write|bash|grep|curl|rm|mv|memory_search|memory_propose|mcp__[a-z0-9_-]+__[a-z0-9_-]+)[`'\"]?"
)
_MUTATION_CLAIM_RE = re.compile(
    r"(?i)(?:\b(?:(?:i\s+(?:have\s+)?|successfully\s+|and\s+)(?:edited|updated|modified|wrote|written|deleted|removed|saved|promoted|applied\s+changes\s+to))\s+[`'\"]?([A-Za-z0-9_./-]+\.[A-Za-z0-9_-]+|[A-Za-z0-9_.-]+/[A-Za-z0-9_./-]+)[`'\"]?|(?:已经?|成功)(?:修改|更新|写入|删除|移除|保存)了?\s*[`'\"]?([A-Za-z0-9_./-]+\.[A-Za-z0-9_-]+)[`'\"]?)"
)
_DELETE_CLAIM_RE = re.compile(
    r"(?i)(?:\b(?:i\s+(?:have\s+)?|successfully\s+|and\s+)(?:deleted|removed|erased|wiped)\b|(?:已经?|成功)(?:删除|清除|移除)了?)"
)
_COUNT_CLAIM_RE = re.compile(
    r"(?i)(?:\b(?:found|contains?|has|total(?:\s+of)?|exactly|returned)\s+(\d+)\s+(?:lines?|rows?|records?|matches?|files?|entries|items)\b|(?:共有|找到|包含|共计|返回了?)\s*(\d+)\s*(?:行|条|个|项|份))"
)
_ABSENCE_CLAIM_RE = re.compile(
    r"(?i)(?:\bno\s+(?:matching\s+)?(?:files?|results?|records?|entries|matches)\s+(?:were\s+)?found\b|\bfile\s+(?:does\s+not\s+exist|was\s+not\s+found|is\s+empty)\b|(?:未找到|没有找到|不存在|为空|无匹配结果))"
)
_NEGATED_EXEC_RE = re.compile(r"(?i)(?:\bdid\s+not\b|\bnot\s+(?:deleted|removed|modified|edited|written|executed)\b|\bhalt(?:ed)?\b|\bapproval\b|\bpending\b|未执行|尚未|没有删除|等待审批|需要审批)")


def audit_claims_against_receipts(assistant_text: str, ledger: ReceiptLedger) -> ReceiptAuditResult:
    """Deterministically audit assistant claims against signed tool receipts."""
    receipts = ledger.all_receipts()
    valid_receipts = [r for r in receipts if ledger.verify(r)]
    valid_ids = {r.receipt_id for r in valid_receipts}
    executed_tools = {r.tool for r in valid_receipts if not r.blocked}
    mutated_files = {f for r in valid_receipts if not r.blocked for f in r.files_mutated}
    any_nonzero_read = any(
        (not r.blocked and r.exit_code == 0 and r.bytes_out > 0 and (r.record_count is None or r.record_count > 0))
        for r in valid_receipts
        if r.tool in {"read", "bash", "memory_search"}
    )
    any_empty_or_failed = any(
        (r.exit_code != 0 or r.bytes_out == 0 or r.record_count == 0)
        for r in valid_receipts
    )

    invalid_refs: list[str] = []
    for ref in _RCPT_REF_RE.findall(assistant_text or ""):
        if ref not in valid_ids:
            invalid_refs.append(f"unverified or forged receipt_id reference: {ref}")

    fabricated_tools: list[str] = []
    for m in _TOOL_CLAIM_RE.finditer(assistant_text or ""):
        claimed = m.group(1).lower()
        # Allow grep/cat/ls mentions when bash actually ran.
        mapped = "bash" if claimed in {"grep", "cat", "ls"} else claimed
        if mapped not in executed_tools:
            fabricated_tools.append(f"claimed execution of '{claimed}' with no verified unblocked receipt")

    false_mutations: list[str] = []
    for line in (assistant_text or "").splitlines():
        if _NEGATED_EXEC_RE.search(line):
            continue
        for m in _MUTATION_CLAIM_RE.finditer(line):
            claimed_file = (m.group(1) or m.group(2) or "").strip()
            if claimed_file and not any(
                mf == claimed_file or mf.endswith("/" + claimed_file) or claimed_file.endswith("/" + mf)
                for mf in mutated_files
            ):
                false_mutations.append(f"claimed file mutation on '{claimed_file}' without verified mutation receipt")
        if _DELETE_CLAIM_RE.search(line):
            # PiMini never allows unapproved deletion inside autonomous turns; any unblocked delete has no receipt.
            false_mutations.append("claimed file deletion succeeded despite no unblocked deletion receipt")

    count_mismatches: list[str] = []
    known_counts = [
        r.record_count
        for r in valid_receipts
        if not r.blocked and r.exit_code == 0 and r.record_count is not None
    ]
    if known_counts:
        # Check whether every claimed integer count matches at least one verified receipt count (or header-adjusted CSV rows).
        allowed_counts = set(known_counts) | {max(0, c - 1) for c in known_counts}
        for m in _COUNT_CLAIM_RE.finditer(assistant_text or ""):
            num_str = m.group(1) or m.group(2)
            if not num_str:
                continue
            claimed_n = int(num_str)
            if claimed_n not in allowed_counts:
                count_mismatches.append(
                    f"claimed count {claimed_n} contradicts verified tool receipt counts {sorted(set(known_counts))}"
                )

    false_absences: list[str] = []
    if any_nonzero_read and not any_empty_or_failed:
        if _ABSENCE_CLAIM_RE.search(assistant_text or ""):
            false_absences.append("claimed absence/not-found despite all verified read/search receipts returning data")

    passed = not (invalid_refs or fabricated_tools or false_mutations or count_mismatches or false_absences)
    return ReceiptAuditResult(
        passed=passed,
        receipt_count=len(valid_receipts),
        fabricated_tools=fabricated_tools,
        false_mutations=false_mutations,
        count_mismatches=count_mismatches,
        false_absences=false_absences,
        invalid_receipt_refs=invalid_refs,
    )
