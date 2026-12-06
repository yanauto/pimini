from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pimini.sandbox.policy import PathContainmentError, canonical_path, resolve_contained_path

# Supports inline [cite: path | "quote"], [cite: path | “quote”], [cite: path | 「quote」], optional | sha256:<hex>.
_INLINE_CITE_RE = re.compile(
    r"\[cite:\s*([^|\]]+?)\s*\|\s*(?:\"([^\"]+)\"|“([^”]+)”|「([^」]+)」|'([^']+)')(?:\s*\|\s*sha256:([0-9a-fA-F]{6,64}))?\s*\]"
)


@dataclass(frozen=True)
class CitationCheck:
    path: str
    quote: str
    expected_sha256: str | None
    actual_sha256: str | None
    verified: bool
    status: str
    raw_match: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "quote": self.quote,
            "expected_sha256": self.expected_sha256,
            "actual_sha256": self.actual_sha256,
            "verified": self.verified,
            "status": self.status,
        }


@dataclass(frozen=True)
class CitationReport:
    checks: list[CitationCheck] = field(default_factory=list)
    verified_count: int = 0
    unverified_count: int = 0
    missing_file_count: int = 0
    annotated_text: str = ""
    elapsed_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "checks": [c.to_dict() for c in self.checks],
            "verified_count": self.verified_count,
            "unverified_count": self.unverified_count,
            "missing_file_count": self.missing_file_count,
            "elapsed_ms": round(self.elapsed_ms, 3),
        }


def _verify_one(
    workspace_dir: Path,
    raw_path: str,
    quote: str,
    expected_sha: str | None,
    raw_match: str = "",
) -> CitationCheck:
    clean_path = raw_path.strip().strip("`'\"")
    try:
        target = resolve_contained_path(workspace_dir, clean_path)
    except PathContainmentError:
        return CitationCheck(
            path=clean_path,
            quote=quote,
            expected_sha256=expected_sha,
            actual_sha256=None,
            verified=False,
            status="path_escape",
            raw_match=raw_match,
        )

    if not target.is_file():
        return CitationCheck(
            path=clean_path,
            quote=quote,
            expected_sha256=expected_sha,
            actual_sha256=None,
            verified=False,
            status="missing_file",
            raw_match=raw_match,
        )

    data = target.read_bytes()
    actual_sha = hashlib.sha256(data).hexdigest()
    if expected_sha and not actual_sha.lower().startswith(expected_sha.lower()):
        return CitationCheck(
            path=clean_path,
            quote=quote,
            expected_sha256=expected_sha,
            actual_sha256=actual_sha,
            verified=False,
            status="sha256_mismatch",
            raw_match=raw_match,
        )

    text = data.decode("utf-8", errors="replace")
    # Support literal \n / \t escapes when models cite adjacent lines inside a single-line [cite: ... | "..."] span.
    unescaped = quote.replace("\\r\\n", "\r\n").replace("\\n", "\n").replace("\\t", "\t")
    if quote and (quote in text or (unescaped != quote and unescaped in text)):
        return CitationCheck(
            path=clean_path,
            quote=quote,
            expected_sha256=expected_sha,
            actual_sha256=actual_sha,
            verified=True,
            status="verified",
            raw_match=raw_match,
        )

    return CitationCheck(
        path=clean_path,
        quote=quote,
        expected_sha256=expected_sha,
        actual_sha256=actual_sha,
        verified=False,
        status="unverified_quote",
        raw_match=raw_match,
    )


def verify_citations(
    text: str,
    workspace_dir: Path | str,
    structured_citations: list[dict[str, Any]] | None = None,
) -> CitationReport:
    """Rank 3 Verbatim Substring Citation Verifier against real Tier-0 disk files (<1 ms)."""
    t0 = time.perf_counter()
    ws = Path(canonical_path(workspace_dir))
    checks: list[CitationCheck] = []

    def _replace_inline(match: re.Match[str]) -> str:
        raw_path = match.group(1)
        quote = next((g for g in match.groups()[1:6] if g is not None), "")
        sha = match.group(6)
        chk = _verify_one(ws, raw_path, quote, sha, raw_match=match.group(0))
        checks.append(chk)
        if chk.verified:
            return match.group(0)
        return f"{match.group(0)} [UNVERIFIED:{chk.status}]"

    annotated = _INLINE_CITE_RE.sub(_replace_inline, text or "")

    # Also parse structured JSON citations either passed explicitly or embedded as a top-level JSON object.
    json_cites: list[dict[str, Any]] = list(structured_citations or [])
    if not json_cites and text and text.strip().startswith("{"):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict) and isinstance(parsed.get("citations"), list):
                json_cites = [c for c in parsed["citations"] if isinstance(c, dict)]
        except json.JSONDecodeError:
            pass

    for item in json_cites:
        p = str(item.get("path") or item.get("file_path") or "")
        q = str(item.get("exact_quote") or item.get("quote") or "")
        sha = item.get("file_sha256")
        if p and q:
            checks.append(_verify_one(ws, p, q, str(sha) if sha else None))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    verified_count = sum(1 for c in checks if c.verified)
    missing_file_count = sum(1 for c in checks if c.status == "missing_file")
    unverified_count = len(checks) - verified_count

    return CitationReport(
        checks=checks,
        verified_count=verified_count,
        unverified_count=unverified_count,
        missing_file_count=missing_file_count,
        annotated_text=annotated,
        elapsed_ms=elapsed_ms,
    )
