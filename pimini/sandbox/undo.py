from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pimini.timeutil import iso_cst


@dataclass
class UndoTaskSummary:
    task_id: str
    workspace_dir: str
    created_at_cst: str
    updated_at_cst: str
    entry_count: int
    rel_paths: list[str]
    rolled_back_at_cst: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "workspace_dir": self.workspace_dir,
            "created_at_cst": self.created_at_cst,
            "updated_at_cst": self.updated_at_cst,
            "entry_count": self.entry_count,
            "rel_paths": self.rel_paths,
            "rolled_back_at_cst": self.rolled_back_at_cst,
        }


def _resolve_contained(workspace_dir: Path, rel_path: str) -> Path:
    ws_real = Path(os.path.realpath(workspace_dir))
    cand = Path(os.path.realpath(ws_real / rel_path))
    try:
        cand.relative_to(ws_real)
    except ValueError as exc:
        raise ValueError(f"undo target escapes workspace: {rel_path} -> {cand}") from exc
    return cand


def find_undo_root(state_dir: Path, workspace_dir: Path | None = None) -> Path:
    """Resolve the undo snapshot root, falling back to <workspace>/.pimini_state/undo when present."""
    direct = state_dir / "undo"
    if direct.is_dir():
        return direct
    if workspace_dir is not None:
        ws_fallback = workspace_dir / ".pimini_state" / "undo"
        if ws_fallback.is_dir():
            return ws_fallback
    return direct


def list_undo_tasks(state_dir: Path, workspace_dir: Path | None = None) -> list[UndoTaskSummary]:
    undo_root = find_undo_root(state_dir, workspace_dir)
    if not undo_root.is_dir():
        return []
    items: list[UndoTaskSummary] = []
    for child in undo_root.iterdir():
        manifest_path = child / "manifest.json"
        if not child.is_dir() or not manifest_path.is_file():
            continue
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        entries = data.get("entries") or []
        rel_paths = list(dict.fromkeys(str(e.get("rel_path", "")) for e in entries if e.get("rel_path")))
        items.append(
            UndoTaskSummary(
                task_id=str(data.get("task_id") or child.name),
                workspace_dir=str(data.get("workspace_dir") or ""),
                created_at_cst=str(data.get("created_at_cst") or ""),
                updated_at_cst=str(data.get("updated_at_cst") or ""),
                entry_count=len(entries),
                rel_paths=rel_paths,
                rolled_back_at_cst=data.get("rolled_back_at_cst"),
            )
        )
    items.sort(key=lambda x: (x.updated_at_cst, x.created_at_cst, x.task_id), reverse=True)
    return items


def rollback_undo_task(
    state_dir: Path,
    *,
    task_id: str | None = None,
    workspace_dir: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    undo_root = find_undo_root(state_dir, workspace_dir)
    if task_id:
        chosen_id = task_id
    else:
        tasks = [t for t in list_undo_tasks(state_dir, workspace_dir) if not t.rolled_back_at_cst and t.entry_count > 0]
        if not tasks:
            raise FileNotFoundError(f"No pending undo snapshots found in {undo_root}")
        chosen_id = tasks[0].task_id

    task_dir = undo_root / chosen_id
    manifest_path = task_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Undo manifest not found for task '{chosen_id}' at {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest.get("entries") or []
    ws_path = Path(workspace_dir).resolve() if workspace_dir is not None else Path(manifest["workspace_dir"]).resolve()

    # Apply in reverse sequence so multi-edit chains restore the exact initial pre-task file state.
    actions: list[dict[str, Any]] = []
    for entry in reversed(entries):
        rel_path = str(entry["rel_path"])
        target = _resolve_contained(ws_path, rel_path)
        existed_before = bool(entry.get("existed_before"))
        if existed_before:
            backup_rel = entry.get("backup_file")
            if not backup_rel:
                raise ValueError(f"Missing backup_file for seq={entry.get('seq')} ({rel_path})")
            backup_path = (task_dir / backup_rel).resolve()
            backup_path.relative_to(task_dir.resolve())
            if not backup_path.is_file():
                raise FileNotFoundError(f"Backup snapshot missing: {backup_path}")
            if not dry_run:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(backup_path.read_bytes())
            actions.append({"seq": entry.get("seq"), "rel_path": rel_path, "action": "restored"})
        else:
            existed_now = target.exists()
            if not dry_run and existed_now:
                target.unlink()
            actions.append(
                {
                    "seq": entry.get("seq"),
                    "rel_path": rel_path,
                    "action": "deleted_created_file" if existed_now else "already_absent",
                }
            )

    rolled_back_at = iso_cst()
    if not dry_run:
        manifest["rolled_back_at_cst"] = rolled_back_at
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return {
        "task_id": chosen_id,
        "workspace_dir": str(ws_path),
        "dry_run": dry_run,
        "rolled_back_at_cst": None if dry_run else rolled_back_at,
        "actions": actions,
    }
