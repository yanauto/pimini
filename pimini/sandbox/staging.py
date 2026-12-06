from __future__ import annotations

import difflib
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

from pimini.sandbox.approval import ApprovalGate, ApprovalItem
from pimini.sandbox.policy import canonical_path, resolve_contained_path


@dataclass(frozen=True)
class StagedChange:
    rel_path: str
    staged_path: str
    workspace_path: str
    before_sha256: str | None
    after_sha256: str
    unified_diff: str
    created_new: bool

    def to_dict(self) -> dict:
        return {
            "rel_path": self.rel_path,
            "staged_path": self.staged_path,
            "workspace_path": self.workspace_path,
            "before_sha256": self.before_sha256,
            "after_sha256": self.after_sha256,
            "unified_diff": self.unified_diff,
            "created_new": self.created_new,
        }


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class StagingArea:
    """Copy-on-write per-task staging area; real workspace stays untouched until out-of-band approval."""

    def __init__(self, workspace_dir: Path | str, state_dir: Path | str, task_id: str) -> None:
        self.workspace_dir = Path(canonical_path(workspace_dir))
        self.state_dir = Path(canonical_path(state_dir))
        self.task_id = task_id
        self.staging_dir = self.state_dir / "staging" / task_id
        self.staging_dir.mkdir(parents=True, exist_ok=True)
        self._changes: dict[str, StagedChange] = {}

    def _rel_and_targets(self, raw_path: str) -> tuple[str, Path, Path]:
        ws_target = resolve_contained_path(self.workspace_dir, raw_path)
        rel = ws_target.relative_to(self.workspace_dir).as_posix()
        st_target = resolve_contained_path(self.staging_dir, rel)
        return rel, ws_target, st_target

    def read_current_text(self, raw_path: str) -> tuple[str, Path, bool]:
        _, ws_target, st_target = self._rel_and_targets(raw_path)
        if st_target.is_file():
            return st_target.read_text(encoding="utf-8", errors="replace"), st_target, True
        return ws_target.read_text(encoding="utf-8", errors="replace"), ws_target, False

    def stage_write(self, raw_path: str, content: str) -> StagedChange:
        rel, ws_target, st_target = self._rel_and_targets(raw_path)
        st_target.parent.mkdir(parents=True, exist_ok=True)
        if ws_target.is_file():
            before_text = ws_target.read_text(encoding="utf-8", errors="replace")
            before_sha = _sha256_text(before_text)
            created_new = False
        else:
            before_text = ""
            before_sha = None
            created_new = True

        st_target.write_text(content, encoding="utf-8")
        after_sha = _sha256_text(content)
        diff = "".join(
            difflib.unified_diff(
                before_text.splitlines(keepends=True),
                content.splitlines(keepends=True),
                fromfile=f"a/{rel}",
                tofile=f"b/{rel}",
            )
        )
        change = StagedChange(
            rel_path=rel,
            staged_path=str(st_target),
            workspace_path=str(ws_target),
            before_sha256=before_sha,
            after_sha256=after_sha,
            unified_diff=diff,
            created_new=created_new,
        )
        self._changes[rel] = change
        return change

    def stage_edit(self, raw_path: str, old_text: str, new_text: str) -> StagedChange:
        if not old_text:
            raise ValueError("old_text must be non-empty")
        rel, ws_target, st_target = self._rel_and_targets(raw_path)
        if st_target.is_file():
            current = st_target.read_text(encoding="utf-8", errors="replace")
        elif ws_target.is_file():
            current = ws_target.read_text(encoding="utf-8", errors="replace")
        else:
            raise FileNotFoundError(f"cannot edit missing file: {rel}")

        count = current.count(old_text)
        if count == 0:
            raise ValueError(f"old_text not found in {rel}")
        if count > 1:
            raise ValueError(f"old_text matched {count} times in {rel}; provide unique context")
        updated = current.replace(old_text, new_text, 1)
        return self.stage_write(rel, updated)

    def stage_edits(self, raw_path: str, edits: list[dict[str, str]]) -> StagedChange:
        """Apply pi 1.8.0-style non-overlapping targeted edits against the original file into staging."""
        if not edits:
            raise ValueError("edits must be a non-empty array of {oldText, newText}")
        rel, ws_target, st_target = self._rel_and_targets(raw_path)
        if st_target.is_file():
            current = st_target.read_text(encoding="utf-8", errors="replace")
        elif ws_target.is_file():
            current = ws_target.read_text(encoding="utf-8", errors="replace")
        else:
            raise FileNotFoundError(f"cannot edit missing file: {rel}")

        spans: list[tuple[int, int, str]] = []
        for idx, item in enumerate(edits):
            old_t = str(item.get("oldText", ""))
            new_t = str(item.get("newText", ""))
            if not old_t:
                raise ValueError(f"edits[{idx}].oldText must be non-empty")
            count = current.count(old_t)
            if count == 0:
                raise ValueError(f"edits[{idx}].oldText not found in {rel}")
            if count > 1:
                raise ValueError(f"edits[{idx}].oldText matched {count} times in {rel}; provide unique context")
            start = current.index(old_t)
            spans.append((start, start + len(old_t), new_t))

        spans.sort(key=lambda s: s[0])
        for i in range(1, len(spans)):
            if spans[i][0] < spans[i - 1][1]:
                raise ValueError("overlapping edits[] regions are not allowed; merge nearby edits")

        parts: list[str] = []
        pos = 0
        for start, end, repl in spans:
            parts.append(current[pos:start])
            parts.append(repl)
            pos = end
        parts.append(current[pos:])
        return self.stage_write(rel, "".join(parts))

    def list_staged(self) -> list[StagedChange]:
        return [self._changes[k] for k in sorted(self._changes)]

    def promote(self, approval: ApprovalItem, gate: ApprovalGate) -> Path:
        if approval.status != "APPROVED":
            raise PermissionError(f"cannot promote without APPROVED status (got {approval.status})")
        if not gate.verify_hmac(approval):
            raise PermissionError("approval HMAC verification failed")
        if approval.action_type != "staged_promotion":
            raise ValueError(f"unexpected action_type for promotion: {approval.action_type}")

        rel = str(approval.payload.get("rel_path", ""))
        expected_sha = str(approval.payload.get("after_sha256", ""))
        rel_clean, ws_target, st_target = self._rel_and_targets(rel)
        if not st_target.is_file():
            raise FileNotFoundError(f"staged file missing: {st_target}")
        staged_text = st_target.read_text(encoding="utf-8")
        actual_sha = _sha256_text(staged_text)
        if expected_sha and actual_sha != expected_sha:
            raise PermissionError("staged file changed after approval; refusing promotion")

        ws_target.parent.mkdir(parents=True, exist_ok=True)
        tmp = ws_target.with_name(f".{ws_target.name}.pimini.tmp")
        tmp.write_text(staged_text, encoding="utf-8")
        os.replace(tmp, ws_target)
        return ws_target
