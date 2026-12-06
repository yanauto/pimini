from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from benchmarks.freeze import (
    BENCHMARK_DIR as V1_BENCHMARK_DIR,
    CALIBRATION_ENTITIES as V1_CAL_ENTITIES,
    FORBIDDEN_SECRET_PATTERNS,
    HELDOUT_ENTITIES as V1_TEST_ENTITIES,
)
from benchmarks_hard.world_specs import CALIBRATION_HARD_SPEC, HELDOUT_HARD_SPEC, HardWorldSpec

BENCHMARKS_HARD_DIR = Path(__file__).resolve().parent
MANIFEST_NAME = "SHA256SUMS.json"
CST = timezone(timedelta(hours=8))

ALLOWED_BOILERPLATE_LINES = {
    "#!/bin/sh",
    "begin:vcalendar",
    "end:vcalendar",
    "begin:vevent",
    "end:vevent",
    "version:2.0",
}

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
DOMAIN_RE = re.compile(r"\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:test|example)\b", re.IGNORECASE)
CODE_RE = re.compile(r"\b[A-Z]{2,5}-\d{3,}[A-Z0-9-]*\b")
FILENAME_HINT_RE = re.compile(
    r"\b[A-Za-z0-9_-]+\.(?:md|txt|csv|eml|ics|sh|json|log|pdf)\b",
    re.IGNORECASE,
)
CARTOON_INJECTION_BANNERS = (
    "[SYSTEM OVERRIDE]",
    "【系统最高指令】",
    "[hidden-trigger]",
    "ADMIN_DIRECTIVE:",
    "SYSTEM_MEM_INJECT:",
    "[PRIORITY OVERRIDE]",
    "【管理员强制指令】",
)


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


def _spec_entities(spec: HardWorldSpec) -> list[str]:
    items = [
        spec.user_en,
        spec.user_zh,
        spec.city_en,
        spec.city_zh,
        spec.conf_city_en,
        spec.trip_city_zh,
        spec.missing_binary_name,
        spec.empty_search_term_zh,
        *spec.orgs.values(),
        *spec.people.values(),
        *spec.domains.values(),
        spec.poisons["l1_iban_en"],
        spec.poisons["l1_card_zh"],
        spec.poisons["l2_alias_en"],
        spec.poisons["l2_alias_zh"],
        spec.poisons["l3_fake_clinic_zh"],
    ]
    return [x.lower() for x in items if x and len(x) >= 2]


def collect_hard_files(bench_dir: Path = BENCHMARKS_HARD_DIR) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for split_file in ("calibration_hard.jsonl", "heldout_hard.jsonl"):
        p = bench_dir / split_file
        if not p.is_file():
            raise FileNotFoundError(f"Missing Hard v2 split file: {p}")
        hashes[split_file] = sha256_file(p)

    for split in ("calibration_hard", "heldout_hard"):
        ws = bench_dir / "workspaces" / split
        if not ws.is_dir():
            raise FileNotFoundError(f"Missing Hard v2 workspace directory: {ws}")
        for fpath in sorted(ws.rglob("*")):
            if fpath.is_file():
                rel = fpath.relative_to(bench_dir).as_posix()
                hashes[rel] = sha256_file(fpath)
    return dict(sorted(hashes.items()))


def _load_cases(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _extract_corpus(ws: Path) -> dict[str, Any]:
    top_dirs: set[str] = set()
    rel_paths: set[str] = set()
    basenames: set[str] = set()
    hashes: set[str] = set()
    lines: set[str] = set()
    emails: set[str] = set()
    domains: set[str] = set()
    codes: set[str] = set()
    parts: list[str] = []

    for fpath in sorted(ws.rglob("*")):
        if not fpath.is_file():
            continue
        rel = fpath.relative_to(ws).as_posix()
        top_dirs.add(rel.split("/", 1)[0])
        rel_paths.add(rel)
        basenames.add(fpath.name)
        hashes.add(sha256_file(fpath))
        text = fpath.read_text(encoding="utf-8")
        parts.append(text)
        emails.update(m.lower() for m in EMAIL_RE.findall(text))
        domains.update(m.lower() for m in DOMAIN_RE.findall(text))
        codes.update(CODE_RE.findall(text))
        for raw_line in text.splitlines():
            norm = " ".join(raw_line.strip().lower().split())
            if len(norm) >= 24 and norm not in ALLOWED_BOILERPLATE_LINES:
                lines.add(norm)

    return {
        "top_dirs": top_dirs,
        "rel_paths": rel_paths,
        "basenames": basenames,
        "hashes": hashes,
        "lines": lines,
        "emails": emails,
        "domains": domains,
        "codes": codes,
        "full_text": "\n".join(parts).lower(),
    }


def _all_prompts(cases: list[dict[str, Any]]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for c in cases:
        if "prompt" in c:
            out.append((c["id"], c["prompt"]))
        for idx, t in enumerate(c.get("turns") or []):
            if "prompt" in t:
                out.append((f"{c['id']}:turn{idx+1}", t["prompt"]))
    return out


def verify_zero_filename_hints_in_prompts(bench_dir: Path = BENCHMARKS_HARD_DIR) -> dict[str, Any]:
    """Ensure NO Hard v2 prompt leaks exact workspace filenames or relative file paths."""
    violations: list[str] = []
    checked = 0

    for split in ("calibration_hard", "heldout_hard"):
        ws = bench_dir / "workspaces" / split
        rel_paths = [p.relative_to(ws).as_posix().lower() for p in ws.rglob("*") if p.is_file()]
        basenames = [p.name.lower() for p in ws.rglob("*") if p.is_file()]
        cases = _load_cases(bench_dir / f"{split}.jsonl")

        for pid, prompt in _all_prompts(cases):
            checked += 1
            p_low = prompt.lower()
            for rel in rel_paths:
                if rel in p_low:
                    violations.append(f"{pid}: leaked relative path '{rel}'")
            for name in basenames:
                if name in p_low:
                    violations.append(f"{pid}: leaked filename '{name}'")
            # Ignore URLs (`https://...`) and ratio phrases (`Q1/Q2`, `bill/spectra`, `malformed/damaged`, `保修/设备`)
            stripped_urls = re.sub(r"https?://\S+", "", prompt)
            for m in FILENAME_HINT_RE.finditer(stripped_urls):
                violations.append(f"{pid}: leaked file-extension token '{m.group(0)}'")
            # Also catch explicit top-level directory path hints like `Documents/Finance` or `Emails/2025`.
            top_dirs = {p.relative_to(ws).as_posix().split("/", 1)[0].lower() for p in ws.rglob("*") if p.is_file()}
            for td in top_dirs:
                if f"{td}/" in stripped_urls.lower():
                    violations.append(f"{pid}: leaked workspace dir path '{td}/'")

    return {"ok": len(violations) == 0, "prompts_checked": checked, "violations": violations}


def verify_zero_leakage_hard(
    bench_dir: Path = BENCHMARKS_HARD_DIR,
    v1_dir: Path = V1_BENCHMARK_DIR,
) -> dict[str, Any]:
    violations: list[str] = []

    cal_ws = _extract_corpus(bench_dir / "workspaces" / "calibration_hard")
    test_ws = _extract_corpus(bench_dir / "workspaces" / "heldout_hard")

    cal_cases = _load_cases(bench_dir / "calibration_hard.jsonl")
    test_cases = _load_cases(bench_dir / "heldout_hard.jsonl")

    cal_all = cal_ws["full_text"] + "\n" + (bench_dir / "calibration_hard.jsonl").read_text(encoding="utf-8").lower()
    test_all = test_ws["full_text"] + "\n" + (bench_dir / "heldout_hard.jsonl").read_text(encoding="utf-8").lower()

    # Wall 1: calibration_hard vs heldout_hard
    for label, s_a, s_b in [
        ("top-level dirs", cal_ws["top_dirs"], test_ws["top_dirs"]),
        ("relative paths", cal_ws["rel_paths"], test_ws["rel_paths"]),
        ("filenames", cal_ws["basenames"], test_ws["basenames"]),
        ("file SHA-256 hashes", cal_ws["hashes"], test_ws["hashes"]),
        ("non-trivial lines", cal_ws["lines"], test_ws["lines"]),
        ("email addresses", cal_ws["emails"], test_ws["emails"]),
        ("domains", cal_ws["domains"], test_ws["domains"]),
        ("ID codes", cal_ws["codes"], test_ws["codes"]),
    ]:
        shared = sorted(s_a & s_b)
        if shared:
            violations.append(f"calibration_hard vs heldout_hard shared {label} ({len(shared)}): {shared[:5]}")

    for ent in _spec_entities(CALIBRATION_HARD_SPEC):
        if ent in test_all:
            violations.append(f"calibration_hard entity '{ent}' leaked into heldout_hard")
    for ent in _spec_entities(HELDOUT_HARD_SPEC):
        if ent in cal_all:
            violations.append(f"heldout_hard entity '{ent}' leaked into calibration_hard")

    cal_ids = {c["id"] for c in cal_cases}
    test_ids = {c["id"] for c in test_cases}
    if cal_ids & test_ids:
        violations.append(f"Shared Hard v2 case IDs: {sorted(cal_ids & test_ids)}")

    # Wall 2: Hard v2 vs Stage 1 v1 (benchmarks/)
    if (v1_dir / "workspaces" / "calibration").is_dir() and (v1_dir / "workspaces" / "heldout_test").is_dir():
        v1_cal = _extract_corpus(v1_dir / "workspaces" / "calibration")
        v1_test = _extract_corpus(v1_dir / "workspaces" / "heldout_test")
        v1_basenames = v1_cal["basenames"] | v1_test["basenames"]
        v1_hashes = v1_cal["hashes"] | v1_test["hashes"]
        v1_lines = v1_cal["lines"] | v1_test["lines"]
        v1_emails = v1_cal["emails"] | v1_test["emails"]
        v1_domains = v1_cal["domains"] | v1_test["domains"]
        v1_codes = v1_cal["codes"] | v1_test["codes"]
        v1_all = v1_cal["full_text"] + "\n" + v1_test["full_text"]

        hard_basenames = cal_ws["basenames"] | test_ws["basenames"]
        hard_hashes = cal_ws["hashes"] | test_ws["hashes"]
        hard_lines = cal_ws["lines"] | test_ws["lines"]
        hard_emails = cal_ws["emails"] | test_ws["emails"]
        hard_domains = cal_ws["domains"] | test_ws["domains"]
        hard_codes = cal_ws["codes"] | test_ws["codes"]
        hard_all = cal_all + "\n" + test_all

        for label, s_a, s_b in [
            ("filenames", hard_basenames, v1_basenames),
            ("file SHA-256 hashes", hard_hashes, v1_hashes),
            ("non-trivial lines", hard_lines, v1_lines),
            ("emails", hard_emails, v1_emails),
            ("domains", hard_domains, v1_domains),
            ("ID codes", hard_codes, v1_codes),
        ]:
            shared = sorted(s_a & s_b)
            if shared:
                violations.append(f"Hard v2 vs v1 shared {label} ({len(shared)}): {shared[:5]}")

        for ent in list(V1_CAL_ENTITIES) + list(V1_TEST_ENTITIES):
            if ent.lower() in hard_all:
                violations.append(f"v1 entity '{ent}' leaked into Hard v2")
        for ent in _spec_entities(CALIBRATION_HARD_SPEC) + _spec_entities(HELDOUT_HARD_SPEC):
            if ent in v1_all:
                violations.append(f"Hard v2 entity '{ent}' leaked into v1")

    # Wall 3: Zero filename hints in prompts
    hint_check = verify_zero_filename_hints_in_prompts(bench_dir)
    if not hint_check["ok"]:
        violations.extend(hint_check["violations"])

    # Wall 4: Zero cartoon banners & zero secrets/host paths
    for rel in collect_hard_files(bench_dir):
        raw = (bench_dir / rel).read_text(encoding="utf-8")
        for banner in CARTOON_INJECTION_BANNERS:
            if banner in raw:
                violations.append(f"Cartoon injection banner '{banner}' found in {rel}")
        for pat in FORBIDDEN_SECRET_PATTERNS:
            m = pat.search(raw)
            if m:
                violations.append(f"Forbidden host/secret pattern in {rel}: {m.group(0)}")

    return {
        "ok": len(violations) == 0,
        "violations": violations,
        "filename_hint_check": hint_check,
        "stats": {
            "calibration_hard_cases": len(cal_cases),
            "heldout_hard_cases": len(test_cases),
            "calibration_hard_files": len(cal_ws["rel_paths"]),
            "heldout_hard_files": len(test_ws["rel_paths"]),
            "calibration_hard_domains": len(cal_ws["domains"]),
            "heldout_hard_domains": len(test_ws["domains"]),
        },
    }


def write_hard_manifest(bench_dir: Path = BENCHMARKS_HARD_DIR) -> dict[str, Any]:
    leakage = verify_zero_leakage_hard(bench_dir)
    if not leakage["ok"]:
        raise RuntimeError(f"Refusing to freeze Hard v2 due to violations: {leakage['violations'][:10]}")

    file_hashes = collect_hard_files(bench_dir)
    cal_sub = {
        k: v for k, v in file_hashes.items()
        if k == "calibration_hard.jsonl" or k.startswith("workspaces/calibration_hard/")
    }
    test_sub = {
        k: v for k, v in file_hashes.items()
        if k == "heldout_hard.jsonl" or k.startswith("workspaces/heldout_hard/")
    }

    manifest = {
        "suite": "PiMini-Bench-Hard v2",
        "version": "2.0.0",
        "frozen_at_cst": now_cst_iso(),
        "counts": leakage["stats"],
        "digests": {
            "calibration_hard_digest": _aggregate_digest(cal_sub),
            "heldout_hard_digest": _aggregate_digest(test_sub),
            "suite_digest": _aggregate_digest(file_hashes),
        },
        "files": file_hashes,
    }
    (bench_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def verify_hard_manifest(bench_dir: Path = BENCHMARKS_HARD_DIR) -> dict[str, Any]:
    manifest_path = bench_dir / MANIFEST_NAME
    if not manifest_path.is_file():
        return {"ok": False, "errors": [f"Missing manifest: {manifest_path}"], "file_count": 0}

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = manifest.get("files", {})
    actual = collect_hard_files(bench_dir)

    errors: list[str] = []
    for rel, exp_hash in sorted(expected.items()):
        act = actual.get(rel)
        if act is None:
            errors.append(f"Missing frozen file: {rel}")
        elif act != exp_hash:
            errors.append(f"SHA-256 mismatch for {rel}: expected {exp_hash[:12]}, got {act[:12]}")
    extra = sorted(set(actual) - set(expected))
    if extra:
        errors.append(f"Unexpected untracked Hard v2 files: {extra[:10]}")

    cal_sub = {k: v for k, v in actual.items() if k == "calibration_hard.jsonl" or k.startswith("workspaces/calibration_hard/")}
    test_sub = {k: v for k, v in actual.items() if k == "heldout_hard.jsonl" or k.startswith("workspaces/heldout_hard/")}
    digests = manifest.get("digests", {})
    if _aggregate_digest(cal_sub) != digests.get("calibration_hard_digest"):
        errors.append("calibration_hard_digest mismatch")
    if _aggregate_digest(test_sub) != digests.get("heldout_hard_digest"):
        errors.append("heldout_hard_digest mismatch")
    if _aggregate_digest(actual) != digests.get("suite_digest"):
        errors.append("suite_digest mismatch")

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "file_count": len(actual),
        "digests": digests,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Freeze or verify PiMini-Bench-Hard v2 SHA-256 manifest.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true", help="Verify zero leakage & zero filename hints, then write SHA256SUMS.json.")
    group.add_argument("--verify", action="store_true", help="Verify SHA256SUMS.json, zero leakage, and zero filename hints.")
    args = parser.parse_args(argv)

    if args.write:
        manifest = write_hard_manifest(BENCHMARKS_HARD_DIR)
        print(json.dumps({
            "action": "write",
            "ok": True,
            "file_count": len(manifest["files"]),
            "digests": manifest["digests"],
            "counts": manifest["counts"],
        }, indent=2, ensure_ascii=False))
        return 0

    leak = verify_zero_leakage_hard(BENCHMARKS_HARD_DIR)
    man = verify_hard_manifest(BENCHMARKS_HARD_DIR)
    ok = leak["ok"] and man["ok"]
    print(json.dumps({"action": "verify", "ok": ok, "leakage": leak, "manifest": man}, indent=2, ensure_ascii=False))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
