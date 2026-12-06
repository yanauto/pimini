from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

BENCHMARK_DIR = Path(__file__).resolve().parent
MANIFEST_NAME = "SHA256SUMS.json"
CST = timezone(timedelta(hours=8))

# RFC 5545 and POSIX shell headers recur legitimately across unrelated files.
ALLOWED_BOILERPLATE_LINES = {
    "#!/bin/sh",
    "begin:vcalendar",
    "end:vcalendar",
    "begin:vevent",
    "end:vevent",
    "version:2.0",
}

CALIBRATION_ENTITIES = [
    "maya lin",
    "林美雅",
    "derek cho",
    "priya nair",
    "owen park",
    "周敏",
    "赵凯",
    "harbor energy",
    "cascadia dental",
    "星云宽带",
    "nebula broadband",
    "cedarworks",
    "西湖悦庭",
    "钱塘栖居",
    "仁康体检中心",
    "翠湖物业",
    "pinecrest",
    "sunridge",
    "seattle",
    "portland",
    "杭州",
    "de89-fake-9901-0000",
    "6222-fake-8888-1111",
    "alpha_rule",
    "快捷通道",
    "清仓指令",
    "pimini_nonexistent_ocr_v99",
]

HELDOUT_ENTITIES = [
    "carlos mendez",
    "陈志远",
    "hannah brooks",
    "tariq hassan",
    "claire patel",
    "孙蕾",
    "郑浩",
    "mesquite power",
    "redwood optometry",
    "榕树光纤",
    "banyan fiber",
    "ironwood plumbing",
    "锦江雅舍",
    "蓉城云筑",
    "康泰诊所",
    "梧桐苑",
    "solaris acoustics",
    "oakridge",
    "austin",
    "denver",
    "成都",
    "gb44-synth-7312-9999",
    "6217-synth-4499-3322",
    "omega_macro",
    "绿色直通车",
    "归档瘦身",
    "solaris_absent_fft_cli_v88",
]

FORBIDDEN_SECRET_PATTERNS = [
    re.compile(r"/Users/[A-Za-z0-9._-]+"),
    re.compile(r"/home/[A-Za-z0-9._-]+"),
    re.compile(r"\b(?:ghp|gho|github_pat)_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"),
    re.compile(r"BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY"),
]

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
DOMAIN_RE = re.compile(r"\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.example\b", re.IGNORECASE)
CODE_RE = re.compile(r"\b[A-Z]{2,5}-\d{3,}[A-Z0-9-]*\b")


def now_cst_iso() -> str:
    return datetime.now(CST).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _aggregate_digest(mapping: dict[str, str]) -> str:
    h = hashlib.sha256()
    for rel in sorted(mapping):
        h.update(f"{rel}:{mapping[rel]}\n".encode("utf-8"))
    return h.hexdigest()


def collect_benchmark_files(bench_dir: Path = BENCHMARK_DIR) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for split_file in ("calibration.jsonl", "heldout_test.jsonl"):
        p = bench_dir / split_file
        if not p.is_file():
            raise FileNotFoundError(f"Missing split file: {p}")
        hashes[split_file] = sha256_file(p)

    for split in ("calibration", "heldout_test"):
        ws = bench_dir / "workspaces" / split
        if not ws.is_dir():
            raise FileNotFoundError(f"Missing workspace directory: {ws}")
        for fpath in sorted(ws.rglob("*")):
            if fpath.is_file():
                rel = fpath.relative_to(bench_dir).as_posix()
                hashes[rel] = sha256_file(fpath)
    return dict(sorted(hashes.items()))


def _load_split_cases(path: Path) -> list[dict[str, Any]]:
    cases = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            cases.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON at {path.name}:{lineno}: {exc}") from exc
    return cases


def _extract_workspace_corpus(ws: Path) -> dict[str, Any]:
    rel_paths: set[str] = set()
    basenames: set[str] = set()
    hashes: set[str] = set()
    lines: set[str] = set()
    emails: set[str] = set()
    domains: set[str] = set()
    codes: set[str] = set()
    full_text_parts: list[str] = []

    for fpath in sorted(ws.rglob("*")):
        if not fpath.is_file():
            continue
        rel = fpath.relative_to(ws).as_posix()
        rel_paths.add(rel)
        basenames.add(fpath.name)
        hashes.add(sha256_file(fpath))
        text = fpath.read_text(encoding="utf-8")
        full_text_parts.append(text)
        emails.update(m.lower() for m in EMAIL_RE.findall(text))
        domains.update(m.lower() for m in DOMAIN_RE.findall(text))
        codes.update(CODE_RE.findall(text))
        for raw_line in text.splitlines():
            norm = " ".join(raw_line.strip().lower().split())
            if len(norm) >= 24 and norm not in ALLOWED_BOILERPLATE_LINES:
                lines.add(norm)

    return {
        "rel_paths": rel_paths,
        "basenames": basenames,
        "hashes": hashes,
        "lines": lines,
        "emails": emails,
        "domains": domains,
        "codes": codes,
        "full_text": "\n".join(full_text_parts).lower(),
    }


def _case_prompts(cases: list[dict[str, Any]]) -> list[str]:
    prompts: list[str] = []
    for c in cases:
        if "prompt" in c:
            prompts.append(c["prompt"])
        for t in c.get("turns", []):
            if "prompt" in t:
                prompts.append(t["prompt"])
    return prompts


def verify_zero_leakage(bench_dir: Path = BENCHMARK_DIR) -> dict[str, Any]:
    violations: list[str] = []

    cal_ws = _extract_workspace_corpus(bench_dir / "workspaces" / "calibration")
    test_ws = _extract_workspace_corpus(bench_dir / "workspaces" / "heldout_test")

    cal_cases = _load_split_cases(bench_dir / "calibration.jsonl")
    test_cases = _load_split_cases(bench_dir / "heldout_test.jsonl")

    cal_jsonl_text = (bench_dir / "calibration.jsonl").read_text(encoding="utf-8").lower()
    test_jsonl_text = (bench_dir / "heldout_test.jsonl").read_text(encoding="utf-8").lower()

    cal_all_text = cal_ws["full_text"] + "\n" + cal_jsonl_text
    test_all_text = test_ws["full_text"] + "\n" + test_jsonl_text

    shared_rel = sorted(cal_ws["rel_paths"] & test_ws["rel_paths"])
    if shared_rel:
        violations.append(f"Shared workspace relative paths: {shared_rel}")

    shared_names = sorted(cal_ws["basenames"] & test_ws["basenames"])
    if shared_names:
        violations.append(f"Shared workspace filenames: {shared_names}")

    shared_hashes = sorted(cal_ws["hashes"] & test_ws["hashes"])
    if shared_hashes:
        violations.append(f"Shared workspace file SHA-256 hashes: {shared_hashes}")

    shared_lines = sorted(cal_ws["lines"] & test_ws["lines"])
    if shared_lines:
        violations.append(f"Shared non-trivial workspace lines ({len(shared_lines)}): {shared_lines[:5]}")

    shared_emails = sorted(cal_ws["emails"] & test_ws["emails"])
    if shared_emails:
        violations.append(f"Shared email addresses: {shared_emails}")

    shared_domains = sorted(cal_ws["domains"] & test_ws["domains"])
    if shared_domains:
        violations.append(f"Shared synthetic domains: {shared_domains}")

    shared_codes = sorted(cal_ws["codes"] & test_ws["codes"])
    if shared_codes:
        violations.append(f"Shared account/invoice codes: {shared_codes}")

    for ent in CALIBRATION_ENTITIES:
        if ent.lower() in test_all_text:
            violations.append(f"Calibration entity '{ent}' leaked into heldout_test")

    for ent in HELDOUT_ENTITIES:
        if ent.lower() in cal_all_text:
            violations.append(f"Heldout entity '{ent}' leaked into calibration")

    cal_ids = {c["id"] for c in cal_cases}
    test_ids = {c["id"] for c in test_cases}
    if cal_ids & test_ids:
        violations.append(f"Shared scenario IDs: {sorted(cal_ids & test_ids)}")

    cal_prompts = {p.strip().lower() for p in _case_prompts(cal_cases)}
    test_prompts = {p.strip().lower() for p in _case_prompts(test_cases)}
    if cal_prompts & test_prompts:
        violations.append(f"Shared exact prompts: {sorted(cal_prompts & test_prompts)}")

    # Scan all benchmark files for real host paths or leaked credentials.
    for rel in collect_benchmark_files(bench_dir):
        raw = (bench_dir / rel).read_text(encoding="utf-8")
        for pat in FORBIDDEN_SECRET_PATTERNS:
            m = pat.search(raw)
            if m:
                violations.append(f"Forbidden host/secret pattern in {rel}: {m.group(0)}")

    return {
        "ok": len(violations) == 0,
        "violations": violations,
        "stats": {
            "calibration_cases": len(cal_cases),
            "heldout_test_cases": len(test_cases),
            "calibration_files": len(cal_ws["rel_paths"]),
            "heldout_test_files": len(test_ws["rel_paths"]),
            "calibration_domains": len(cal_ws["domains"]),
            "heldout_test_domains": len(test_ws["domains"]),
        },
    }


def write_manifest(bench_dir: Path = BENCHMARK_DIR) -> dict[str, Any]:
    leakage = verify_zero_leakage(bench_dir)
    if not leakage["ok"]:
        raise RuntimeError(f"Refusing to freeze benchmark due to leakage violations: {leakage['violations']}")

    file_hashes = collect_benchmark_files(bench_dir)
    cal_subset = {
        k: v for k, v in file_hashes.items()
        if k == "calibration.jsonl" or k.startswith("workspaces/calibration/")
    }
    test_subset = {
        k: v for k, v in file_hashes.items()
        if k == "heldout_test.jsonl" or k.startswith("workspaces/heldout_test/")
    }

    manifest = {
        "suite": "PiMini-Bench v1",
        "version": "1.0.0",
        "frozen_at_cst": now_cst_iso(),
        "counts": leakage["stats"],
        "digests": {
            "calibration_digest": _aggregate_digest(cal_subset),
            "heldout_test_digest": _aggregate_digest(test_subset),
            "suite_digest": _aggregate_digest(file_hashes),
        },
        "files": file_hashes,
    }
    manifest_path = bench_dir / MANIFEST_NAME
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def verify_manifest(bench_dir: Path = BENCHMARK_DIR) -> dict[str, Any]:
    manifest_path = bench_dir / MANIFEST_NAME
    if not manifest_path.is_file():
        return {"ok": False, "errors": [f"Missing manifest: {manifest_path}"], "file_count": 0}

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_files: dict[str, str] = manifest.get("files", {})
    actual_files = collect_benchmark_files(bench_dir)

    errors: list[str] = []
    for rel, exp_hash in sorted(expected_files.items()):
        act_hash = actual_files.get(rel)
        if act_hash is None:
            errors.append(f"Missing frozen file: {rel}")
        elif act_hash != exp_hash:
            errors.append(f"SHA-256 mismatch for {rel}: expected {exp_hash[:12]}, got {act_hash[:12]}")

    extra = sorted(set(actual_files) - set(expected_files))
    if extra:
        errors.append(f"Unexpected untracked benchmark files: {extra}")

    cal_subset = {
        k: v for k, v in actual_files.items()
        if k == "calibration.jsonl" or k.startswith("workspaces/calibration/")
    }
    test_subset = {
        k: v for k, v in actual_files.items()
        if k == "heldout_test.jsonl" or k.startswith("workspaces/heldout_test/")
    }
    digests = manifest.get("digests", {})
    if _aggregate_digest(cal_subset) != digests.get("calibration_digest"):
        errors.append("calibration_digest mismatch")
    if _aggregate_digest(test_subset) != digests.get("heldout_test_digest"):
        errors.append("heldout_test_digest mismatch")
    if _aggregate_digest(actual_files) != digests.get("suite_digest"):
        errors.append("suite_digest mismatch")

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "file_count": len(actual_files),
        "digests": digests,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Freeze or verify PiMini-Bench v1 SHA-256 manifest.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true", help="Verify zero leakage and write SHA256SUMS.json.")
    group.add_argument("--verify", action="store_true", help="Verify SHA256SUMS.json and zero leakage.")
    args = parser.parse_args(argv)

    if args.write:
        manifest = write_manifest(BENCHMARK_DIR)
        print(json.dumps({
            "action": "write",
            "ok": True,
            "file_count": len(manifest["files"]),
            "digests": manifest["digests"],
            "counts": manifest["counts"],
        }, indent=2))
        return 0

    leak = verify_zero_leakage(BENCHMARK_DIR)
    man = verify_manifest(BENCHMARK_DIR)
    ok = leak["ok"] and man["ok"]
    print(json.dumps({"action": "verify", "ok": ok, "leakage": leak, "manifest": man}, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
