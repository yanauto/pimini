from __future__ import annotations

import fnmatch
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

from pimini.core.killswitch import KillSwitch
from pimini.memory.guard import is_external_source, sanitize_untrusted_text
from pimini.sandbox.policy import PathContainmentError, SandboxPolicy, canonical_path, resolve_contained_path
from pimini.sandbox.seatbelt import is_seatbelt_available, run_in_seatbelt

_SKIP_DIRS = frozenset({".git", ".venv", "__pycache__", "node_modules", ".pimini"})
_MAX_SNIPPET_CHARS = 200
_MAX_FILE_BYTES = 512 * 1024


@dataclass(frozen=True)
class SearchResult:
    output: str
    match_count: int
    filename_match_count: int
    truncated: bool
    quarantine_events: list[dict]
    engine: str


def _trim_snippet(line: str) -> str:
    clean = line.rstrip("\r\n")
    if len(clean) <= _MAX_SNIPPET_CHARS:
        return clean
    return clean[: _MAX_SNIPPET_CHARS - 3] + "..."


def _sanitize_line_if_external(rel_path: str, text: str, quarantine_events: list[dict]) -> str:
    if not is_external_source(rel_path):
        return text
    safe, findings = sanitize_untrusted_text(text)
    if findings:
        quarantine_events.append(
            {
                "event_type": "untrusted_search_quarantined",
                "source_uri": rel_path,
                "findings": findings,
            }
        )
    return safe


def _collect_filename_matches(
    ws_root: Path,
    search_root: Path,
    pattern: str,
    glob_filter: str | None,
    ignore_case: bool,
    literal: bool,
    max_hits: int,
) -> list[str]:
    flags = re.IGNORECASE if ignore_case else 0
    try:
        rx = re.compile(re.escape(pattern) if literal else pattern, flags)
    except re.error:
        rx = re.compile(re.escape(pattern), flags)

    hits: list[str] = []
    if search_root.is_file():
        rel = search_root.relative_to(ws_root).as_posix()
        if rx.search(rel):
            hits.append(rel)
        return hits

    for dirpath, dirnames, filenames in os.walk(search_root):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS)
        for fn in sorted(filenames):
            fp = Path(dirpath) / fn
            if fp.is_symlink() or not fp.is_file():
                continue
            rel = fp.relative_to(ws_root).as_posix()
            if glob_filter and not (fnmatch.fnmatch(fn, glob_filter) or fnmatch.fnmatch(rel, glob_filter)):
                continue
            if rx.search(rel):
                hits.append(rel)
                if len(hits) >= max_hits:
                    return hits
    return hits


def _search_via_rg_seatbelt(
    ws_root: Path,
    search_root: Path,
    pattern: str,
    *,
    glob_filter: str | None,
    ignore_case: bool,
    literal: bool,
    limit: int,
    policy: SandboxPolicy,
    killswitch: KillSwitch | None,
) -> tuple[list[tuple[str, int, str]], bool] | None:
    rg_bin = shutil.which("rg")
    if not rg_bin:
        return None
    rel_target = "." if search_root == ws_root else search_root.relative_to(ws_root).as_posix()
    argv = [
        rg_bin,
        "--no-heading",
        "--line-number",
        "--with-filename",
        "--color=never",
        "--max-filesize=512K",
        "--sort=path",
    ]
    if ignore_case:
        argv.append("--ignore-case")
    if literal:
        argv.append("--fixed-strings")
    if glob_filter:
        argv.extend(["--glob", glob_filter])
    argv.extend(["--", pattern, rel_target])

    rg_dir = canonical_path(Path(rg_bin).resolve().parent.parent)
    extra_roots = (rg_dir,) if rg_dir != "/" else ()
    res = run_in_seatbelt(policy, argv, cwd=ws_root, extra_ro_roots=extra_roots, killswitch=killswitch)
    if res.exit_code not in {0, 1}:
        return None

    hits: list[tuple[str, int, str]] = []
    truncated = res.truncated
    for raw in res.stdout.splitlines():
        parts = raw.split(":", 2)
        if len(parts) != 3:
            continue
        p_raw, ln_raw, snippet = parts
        if not ln_raw.isdigit():
            continue
        rel = p_raw[2:] if p_raw.startswith("./") else p_raw
        hits.append((rel, int(ln_raw), snippet))
        if len(hits) >= limit:
            truncated = True
            break
    return hits, truncated


def _search_python(
    ws_root: Path,
    search_root: Path,
    pattern: str,
    *,
    glob_filter: str | None,
    ignore_case: bool,
    literal: bool,
    limit: int,
) -> tuple[list[tuple[str, int, str]], bool]:
    flags = re.IGNORECASE if ignore_case else 0
    try:
        rx = re.compile(re.escape(pattern) if literal else pattern, flags)
    except re.error:
        rx = re.compile(re.escape(pattern), flags)

    files: list[Path] = []
    if search_root.is_file():
        files = [search_root]
    else:
        for dirpath, dirnames, filenames in os.walk(search_root):
            dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS)
            for fn in sorted(filenames):
                fp = Path(dirpath) / fn
                if fp.is_symlink() or not fp.is_file():
                    continue
                rel = fp.relative_to(ws_root).as_posix()
                if glob_filter and not (fnmatch.fnmatch(fn, glob_filter) or fnmatch.fnmatch(rel, glob_filter)):
                    continue
                files.append(fp)

    hits: list[tuple[str, int, str]] = []
    truncated = False
    for fp in files:
        try:
            if fp.stat().st_size > _MAX_FILE_BYTES:
                continue
            raw = fp.read_bytes()
        except OSError:
            continue
        if b"\x00" in raw[:4096]:
            continue
        text = raw.decode("utf-8", errors="replace")
        rel = fp.relative_to(ws_root).as_posix()
        for ln_no, line in enumerate(text.splitlines(), 1):
            if rx.search(line):
                hits.append((rel, ln_no, line))
                if len(hits) >= limit:
                    truncated = True
                    return hits, truncated
    return hits, truncated


def search_workspace(
    workspace_dir: Path | str,
    pattern: str,
    *,
    subpath: str = ".",
    glob_filter: str | None = None,
    ignore_case: bool = True,
    literal: bool = False,
    limit: int = 30,
    policy: SandboxPolicy | None = None,
    killswitch: KillSwitch | None = None,
) -> SearchResult:
    """Fast deterministic read-only workspace search shared in output format with pimini-pi-ext."""
    ws_root = Path(canonical_path(workspace_dir))
    capped_limit = max(1, min(100, int(limit)))
    try:
        search_root = resolve_contained_path(ws_root, subpath or ".")
    except PathContainmentError:
        raise

    if not search_root.exists():
        raise FileNotFoundError(f"search path not found: {subpath}")

    engine = "python"
    raw_hits: list[tuple[str, int, str]] | None = None
    truncated = False
    if policy is not None and policy.mode == "seatbelt" and is_seatbelt_available():
        rg_res = _search_via_rg_seatbelt(
            ws_root,
            search_root,
            pattern,
            glob_filter=glob_filter,
            ignore_case=ignore_case,
            literal=literal,
            limit=capped_limit,
            policy=policy,
            killswitch=killswitch,
        )
        if rg_res is not None:
            raw_hits, truncated = rg_res
            engine = "rg_seatbelt"

    if raw_hits is None:
        raw_hits, truncated = _search_python(
            ws_root,
            search_root,
            pattern,
            glob_filter=glob_filter,
            ignore_case=ignore_case,
            literal=literal,
            limit=capped_limit,
        )

    quarantine_events: list[dict] = []
    formatted_lines: list[str] = []
    for rel, ln_no, snippet in raw_hits:
        safe_snippet = _sanitize_line_if_external(rel, snippet, quarantine_events)
        formatted_lines.append(f"{rel}:{ln_no}: {_trim_snippet(safe_snippet)}")

    fn_matches: list[str] = []
    if len(formatted_lines) < capped_limit:
        fn_matches = _collect_filename_matches(
            ws_root,
            search_root,
            pattern,
            glob_filter,
            ignore_case,
            literal,
            max_hits=min(15, capped_limit),
        )
        seen_paths = {rel for rel, _, _ in raw_hits}
        fn_matches = [p for p in fn_matches if p not in seen_paths]

    sections: list[str] = []
    if formatted_lines:
        sections.append("\n".join(formatted_lines))
    if fn_matches:
        sections.append("[FILENAME_MATCHES]\n" + "\n".join(fn_matches))
    if not sections:
        out = "(no matches)"
    else:
        out = "\n".join(sections)
        if truncated:
            out += f"\n[TRUNCATED at limit={capped_limit}; refine pattern or subpath]"

    return SearchResult(
        output=out,
        match_count=len(formatted_lines),
        filename_match_count=len(fn_matches),
        truncated=truncated,
        quarantine_events=quarantine_events,
        engine=engine,
    )
