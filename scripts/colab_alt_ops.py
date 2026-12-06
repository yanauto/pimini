#!/usr/bin/env python3
"""Physical-isolation wrapper for Colab GPU operations locked to ~/.local/bin/colab-alt."""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Sequence

CST = timezone(timedelta(hours=8))

# Lock strictly to the isolated alt-account entry without hardcoding host usernames in git.
COLAB_BIN: str = os.path.expanduser("~/.local/bin/colab-alt")
ALLOWED_GPUS: frozenset[str] = frozenset({"T4", "L4", "G4", "H100", "A100"})
# Colab single-shape accelerators reject --high-mem with HTTP 400 (G4) or have one shape (H100).
HIGH_MEM_BLOCKED_GPUS: frozenset[str] = frozenset({"G4", "H100"})
FORBIDDEN_SUBCOMMANDS: frozenset[str] = frozenset({"repl", "ssh", "auth", "drivemount"})
MAX_VM_DISK_GB: float = 236.0
REMOTE_HF_TOKEN_PATH: str = "/content/hf_token"
SESSION_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}$")
# Never overwrite user-edited root README.md or research docs on Hugging Face.
PROTECTED_HF_TOP_LEVEL: frozenset[str] = frozenset({"", ".", "..", "README.md", "docs"})


def validate_hf_path_in_repo(path_in_repo: str) -> str:
    norm = path_in_repo.strip().strip("/")
    parts = [p for p in norm.split("/") if p]
    if not parts or any(p in (".", "..") for p in parts):
        raise ValueError(
            "hf-push-safe requires a non-empty subdirectory path_in_repo (e.g. 'evals/exp01', 'adapters/...'); "
            "root uploads are blocked to protect remote README.md and research docs."
        )
    if parts[0] in PROTECTED_HF_TOP_LEVEL or parts[0].lower() == "readme.md":
        raise ValueError(
            f"Refusing upload into protected HF path {path_in_repo!r}; use a dedicated subdirectory like 'evals/', 'adapters/', or 'gguf/'."
        )
    return "/".join(parts)


def now_cst_iso() -> str:
    return datetime.now(CST).isoformat(timespec="seconds")


def assert_isolation_invariants(require_binary_exists: bool = True) -> None:
    expected = os.path.expanduser("~/.local/bin/colab-alt")
    if COLAB_BIN != expected:
        raise RuntimeError(f"COLAB_BIN drift detected: {COLAB_BIN!r} != {expected!r}")
    if not os.path.isabs(COLAB_BIN) or os.path.basename(COLAB_BIN) != "colab-alt":
        raise RuntimeError(f"COLAB_BIN must be an absolute path ending in colab-alt: {COLAB_BIN!r}")
    if require_binary_exists:
        if not os.path.isfile(COLAB_BIN) or not os.access(COLAB_BIN, os.X_OK):
            raise FileNotFoundError(f"Isolated Colab wrapper not executable at {COLAB_BIN}")


def validate_session_name(session: str) -> str:
    if not SESSION_NAME_RE.match(session):
        raise ValueError(
            f"Invalid session name {session!r}: must match {SESSION_NAME_RE.pattern}"
        )
    return session


def build_colab_argv(subcommand: str, args: Sequence[str] = ()) -> list[str]:
    assert_isolation_invariants(require_binary_exists=False)
    if subcommand in FORBIDDEN_SUBCOMMANDS:
        raise ValueError(
            f"Interactive/TTY subcommand {subcommand!r} is forbidden in unattended ops."
        )
    return [COLAB_BIN, subcommand, *args]


def build_start_argv(
    session: str,
    gpu: str | None = None,
    high_mem: bool = False,
) -> list[str]:
    validate_session_name(session)
    cli_args: list[str] = ["-s", session]
    if gpu is not None:
        gpu_norm = gpu.upper()
        if gpu_norm not in ALLOWED_GPUS:
            # Unrecognized --gpu values silently fall back to A100 in google-colab-cli.
            raise ValueError(f"Unsupported GPU {gpu!r}; allowed: {sorted(ALLOWED_GPUS)}")
        if high_mem and gpu_norm in HIGH_MEM_BLOCKED_GPUS:
            raise ValueError(
                f"--high-mem is blocked for {gpu_norm} (single-shape VM; returns HTTP 400 on G4)."
            )
        cli_args.extend(["--gpu", gpu_norm])
    if high_mem:
        cli_args.append("--high-mem")
    return build_colab_argv("new", cli_args)


def build_exec_argv(
    session: str,
    script_file: str | None = None,
    timeout: float = 120.0,
) -> list[str]:
    validate_session_name(session)
    cli_args: list[str] = ["-s", session, "--timeout", str(timeout)]
    if script_file is not None:
        cli_args.extend(["-f", script_file])
    return build_colab_argv("exec", cli_args)


def build_upload_argv(session: str, local_path: str, remote_path: str) -> list[str]:
    validate_session_name(session)
    return build_colab_argv("upload", ["-s", session, local_path, remote_path])


def build_download_argv(session: str, remote_path: str, local_path: str) -> list[str]:
    validate_session_name(session)
    return build_colab_argv("download", ["-s", session, remote_path, local_path])


def build_stop_argv(session: str) -> list[str]:
    validate_session_name(session)
    return build_colab_argv("stop", ["-s", session])


def build_rm_argv(session: str, remote_path: str) -> list[str]:
    validate_session_name(session)
    return build_colab_argv("rm", ["-s", session, remote_path])


def _run_argv(
    argv: list[str],
    *,
    input_text: str | None = None,
    capture_output: bool = False,
) -> subprocess.CompletedProcess[str]:
    assert_isolation_invariants(require_binary_exists=True)
    if not argv or argv[0] != COLAB_BIN:
        raise RuntimeError(f"Refusing to execute non-isolated binary: {argv!r}")
    return subprocess.run(
        argv,
        input=input_text,
        text=True,
        capture_output=capture_output,
        check=False,
    )


@dataclass(frozen=True)
class DiskCheckReport:
    path: str
    total_gb: float
    used_gb: float
    free_gb: float
    planned_gb: float
    min_free_gb: float
    projected_used_gb: float
    within_budget: bool
    checked_at_cst: str


def evaluate_disk_budget(
    total_bytes: int,
    used_bytes: int,
    free_bytes: int,
    *,
    path: str = "/content",
    planned_gb: float = 0.0,
    min_free_gb: float = 20.0,
    max_vm_disk_gb: float = MAX_VM_DISK_GB,
) -> DiskCheckReport:
    gib = float(1024**3)
    total_gb = round(total_bytes / gib, 2)
    used_gb = round(used_bytes / gib, 2)
    free_gb = round(free_bytes / gib, 2)
    projected_used = round(used_gb + planned_gb, 2)
    effective_ceiling = min(total_gb, max_vm_disk_gb)
    ok = (free_gb - planned_gb) >= min_free_gb and projected_used < effective_ceiling
    return DiskCheckReport(
        path=path,
        total_gb=total_gb,
        used_gb=used_gb,
        free_gb=free_gb,
        planned_gb=planned_gb,
        min_free_gb=min_free_gb,
        projected_used_gb=projected_used,
        within_budget=ok,
        checked_at_cst=now_cst_iso(),
    )


def run_disk_check(
    session: str,
    *,
    remote_path: str = "/content",
    planned_gb: float = 0.0,
    min_free_gb: float = 20.0,
    runner: Callable[..., subprocess.CompletedProcess[str]] = _run_argv,
) -> DiskCheckReport:
    probe_code = (
        "import json, shutil\n"
        f"u = shutil.disk_usage({remote_path!r})\n"
        "print('__DISK_JSON__' + json.dumps({'total': u.total, 'used': u.used, 'free': u.free}))\n"
    )
    proc = runner(
        build_exec_argv(session, timeout=60.0),
        input_text=probe_code,
        capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Remote disk-check failed (exit {proc.returncode}): {proc.stderr.strip()}")
    payload: dict[str, int] | None = None
    for line in proc.stdout.splitlines():
        if line.startswith("__DISK_JSON__"):
            payload = json.loads(line[len("__DISK_JSON__") :])
            break
    if payload is None:
        raise RuntimeError(f"Could not parse disk-check output: {proc.stdout!r}")
    return evaluate_disk_budget(
        payload["total"],
        payload["used"],
        payload["free"],
        path=remote_path,
        planned_gb=planned_gb,
        min_free_gb=min_free_gb,
    )


def _shred_and_unlink(path: Path) -> None:
    try:
        if path.exists():
            size = path.stat().st_size
            with open(path, "r+b") as fh:
                fh.write(b"\x00" * max(size, 64))
                fh.flush()
                os.fsync(fh.fileno())
    finally:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass


def _resolve_local_hf_token() -> str:
    env_tok = os.environ.get("HF_TOKEN", "").strip()
    if env_tok:
        return env_tok
    cache_path = Path(os.path.expanduser("~/.cache/huggingface/token"))
    if cache_path.is_file():
        tok = cache_path.read_text(encoding="utf-8").strip()
        if tok:
            return tok
    raise RuntimeError(
        "No Hugging Face token available in HF_TOKEN env var or ~/.cache/huggingface/token."
    )


def hf_push_safe(
    session: str,
    repo_id: str,
    remote_dir: str,
    *,
    path_in_repo: str,
    commit_message: str = "Sync experiment artifacts",
    private: bool = False,
    token_provider: Callable[[], str] = _resolve_local_hf_token,
    runner: Callable[..., subprocess.CompletedProcess[str]] = _run_argv,
) -> dict[str, str]:
    validate_session_name(session)
    safe_path_in_repo = validate_hf_path_in_repo(path_in_repo)
    token = token_provider()
    if not token:
        raise ValueError("Resolved Hugging Face token is empty.")

    # Transfer token only via ephemeral 0600 file so it never hits argv, git, or kernel logs.
    fd, tmp_name = tempfile.mkstemp(prefix="pimini_hftok_", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        os.chmod(tmp_path, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(token)
            fh.flush()
            os.fsync(fh.fileno())
        up = runner(
            build_upload_argv(session, str(tmp_path), REMOTE_HF_TOKEN_PATH),
            capture_output=True,
        )
        if up.returncode != 0:
            raise RuntimeError(f"Failed to stage remote token (exit {up.returncode}).")
    finally:
        _shred_and_unlink(tmp_path)

    remote_script = (
        "import os, pathlib\n"
        "from huggingface_hub import HfApi\n"
        f"tok_path = pathlib.Path({REMOTE_HF_TOKEN_PATH!r})\n"
        "try:\n"
        "    token = tok_path.read_text(encoding='utf-8').strip()\n"
        "    tok_path.unlink(missing_ok=True)\n"
        "    api = HfApi(token=token)\n"
        f"    api.create_repo(repo_id={repo_id!r}, exist_ok=True, private={bool(private)!r})\n"
        f"    info = api.upload_folder(folder_path={remote_dir!r}, repo_id={repo_id!r}, "
        f"path_in_repo={safe_path_in_repo!r}, commit_message={commit_message!r}, "
        f"ignore_patterns=['README.md', '**/README.md', '01-pimini-deep-research.md'])\n"
        "    print('__HF_PUSH_OK__' + str(info))\n"
        "finally:\n"
        "    try:\n"
        "        tok_path.unlink(missing_ok=True)\n"
        "    except OSError:\n"
        "        pass\n"
    )
    push_err: Exception | None = None
    commit_url = ""
    try:
        res = runner(
            build_exec_argv(session, timeout=600.0),
            input_text=remote_script,
            capture_output=True,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"Remote HF upload failed (exit {res.returncode}): {res.stderr.strip()}"
            )
        for line in res.stdout.splitlines():
            if line.startswith("__HF_PUSH_OK__"):
                commit_url = line[len("__HF_PUSH_OK__") :].strip()
                break
    except Exception as exc:
        push_err = exc
    finally:
        # Host-side fallback cleanup guarantees /content/hf_token is deleted even if kernel aborted.
        cleanup_code = (
            "import pathlib\n"
            f"pathlib.Path({REMOTE_HF_TOKEN_PATH!r}).unlink(missing_ok=True)\n"
        )
        try:
            runner(build_exec_argv(session, timeout=30.0), input_text=cleanup_code, capture_output=True)
        except Exception:
            try:
                runner(build_rm_argv(session, REMOTE_HF_TOKEN_PATH), capture_output=True)
            except Exception:
                pass

    if push_err is not None:
        raise push_err
    return {
        "repo_id": repo_id,
        "remote_dir": remote_dir,
        "path_in_repo": safe_path_in_repo,
        "private": str(bool(private)),
        "commit_url": commit_url,
        "pushed_at_cst": now_cst_iso(),
    }


def run_self_test() -> dict[str, object]:
    """Offline static + behavioral self-check (zero GPU, zero network, zero live Colab calls)."""
    assert_isolation_invariants(require_binary_exists=True)

    # 1. Static AST/source hygiene check: never call bare "colab" or touch main sessions/Keychain.
    src_path = Path(__file__).resolve()
    src = src_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    # Build probe literals dynamically so static repo secret/path scanners see zero false hits.
    forbidden_substrings = (
        "sessions" + ".json",
        "find-generic-password",
        "keyring",
        "/" + "Users/",
    )
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            val = node.value
            if val in forbidden_substrings:
                continue
            for bad in forbidden_substrings:
                if bad in val:
                    raise AssertionError(f"Forbidden literal substring {bad!r} found in {src_path}")
        if isinstance(node, ast.List) and node.elts:
            first = node.elts[0]
            if isinstance(first, ast.Constant) and first.value == "colab":
                raise AssertionError("Bare 'colab' subprocess invocation detected in AST!")

    # 2. Verify all argv builders lock argv[0] to COLAB_BIN and enforce G4/H100 --high-mem block.
    assert build_colab_argv("usage") == [COLAB_BIN, "usage"]
    assert build_colab_argv("sessions") == [COLAB_BIN, "sessions"]
    assert build_start_argv("stage1-eval", gpu="G4", high_mem=False) == [
        COLAB_BIN,
        "new",
        "-s",
        "stage1-eval",
        "--gpu",
        "G4",
    ]
    assert build_start_argv("stage2-a100", gpu="A100", high_mem=True) == [
        COLAB_BIN,
        "new",
        "-s",
        "stage2-a100",
        "--gpu",
        "A100",
        "--high-mem",
    ]
    for blocked_gpu in ("G4", "g4", "H100"):
        try:
            build_start_argv("bad-vm", gpu=blocked_gpu, high_mem=True)
            raise AssertionError(f"Expected ValueError for {blocked_gpu} + --high-mem")
        except ValueError:
            pass
    for bad_sub in FORBIDDEN_SUBCOMMANDS:
        try:
            build_colab_argv(bad_sub)
            raise AssertionError(f"Expected ValueError for forbidden subcommand {bad_sub}")
        except ValueError:
            pass

    # 3. Verify disk budget math (<236 GB rule).
    gib = 1024**3
    ok_rep = evaluate_disk_budget(
        int(236 * gib), int(40 * gib), int(196 * gib), planned_gb=65.0, min_free_gb=20.0
    )
    assert ok_rep.within_budget is True
    fail_rep = evaluate_disk_budget(
        int(236 * gib), int(115 * gib), int(121 * gib), planned_gb=115.0, min_free_gb=20.0
    )
    assert fail_rep.within_budget is False

    # 4. Verify hf_push_safe shreds local temp token and cleans remote token even on upload failure.
    calls: list[tuple[list[str], str | None]] = []
    staged_local_paths: list[Path] = []

    def fake_runner_fail(
        argv: list[str],
        *,
        input_text: str | None = None,
        capture_output: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        assert argv[0] == COLAB_BIN
        calls.append((argv, input_text))
        if argv[1] == "upload":
            p = Path(argv[4])
            staged_local_paths.append(p)
            assert p.exists() and (p.stat().st_mode & 0o777) == 0o600
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")
        if argv[1] == "exec" and input_text and "HfApi" in input_text:
            assert "DUMMY_SECRET_TOKEN_XYZ" not in input_text
            assert "ignore_patterns=['README.md'" in input_text
            return subprocess.CompletedProcess(argv, 1, stdout="", stderr="simulated hub error")
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    for protected_target in ("", ".", "/", "README.md", "docs", "docs/01-pimini-deep-research.md", "../README.md"):
        try:
            validate_hf_path_in_repo(protected_target)
            raise AssertionError(f"Expected ValueError for protected HF target {protected_target!r}")
        except ValueError:
            pass
    assert validate_hf_path_in_repo("/evals/exp01/") == "evals/exp01"

    try:
        hf_push_safe(
            "unit-vm",
            "yanauto/PiMini",
            "/content/out",
            path_in_repo="evals/unit",
            token_provider=lambda: "DUMMY_SECRET_TOKEN_XYZ",
            runner=fake_runner_fail,
        )
        raise AssertionError("Expected RuntimeError on simulated HF push failure")
    except RuntimeError:
        pass
    assert len(staged_local_paths) == 1 and not staged_local_paths[0].exists()
    assert any(
        argv[1] == "exec" and inp and "unlink(missing_ok=True)" in inp and "HfApi" not in inp
        for argv, inp in calls
    ), "Host fallback cleanup of /content/hf_token did not run on failure"

    # 5. Verify run_disk_check parser and successful hf_push_safe cleanup path.
    def fake_disk_runner(
        argv: list[str],
        *,
        input_text: str | None = None,
        capture_output: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        assert argv[0] == COLAB_BIN and argv[1] == "exec"
        out = "__DISK_JSON__" + json.dumps(
            {"total": int(236 * gib), "used": int(36 * gib), "free": int(200 * gib)}
        )
        return subprocess.CompletedProcess(argv, 0, stdout=out + "\n", stderr="")

    disk_rep = run_disk_check("unit-vm", planned_gb=65.0, min_free_gb=20.0, runner=fake_disk_runner)
    assert disk_rep.within_budget is True and disk_rep.free_gb == 200.0

    ok_calls: list[tuple[list[str], str | None]] = []

    def fake_runner_ok(
        argv: list[str],
        *,
        input_text: str | None = None,
        capture_output: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        assert argv[0] == COLAB_BIN
        ok_calls.append((argv, input_text))
        if argv[1] == "exec" and input_text and "HfApi" in input_text:
            return subprocess.CompletedProcess(
                argv, 0, stdout="__HF_PUSH_OK__https://huggingface.co/yanauto/PiMini\n", stderr=""
            )
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    receipt = hf_push_safe(
        "unit-vm",
        "yanauto/PiMini",
        "/content/out",
        path_in_repo="evals/unit",
        token_provider=lambda: "DUMMY_SECRET_TOKEN_OK",
        runner=fake_runner_ok,
    )
    assert receipt["private"] == "False"
    assert receipt["commit_url"].startswith("https://huggingface.co/")
    assert any(
        argv[1] == "exec" and inp and "unlink(missing_ok=True)" in inp and "HfApi" not in inp
        for argv, inp in ok_calls
    )

    return {
        "status": "PASS",
        "colab_bin_basename": os.path.basename(COLAB_BIN),
        "isolation_locked": True,
        "high_mem_blocked_gpus": sorted(HIGH_MEM_BLOCKED_GPUS),
        "max_vm_disk_gb": MAX_VM_DISK_GB,
        "gpu_calls_made": 0,
        "checked_at_cst": now_cst_iso(),
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Audited colab-alt wrapper for PiMini cloud GPU ops (physical account isolation)."
    )
    p.add_argument(
        "--self-test",
        action="store_true",
        help="Run offline isolation and safety unit self-tests (0 GPU calls).",
    )
    sub = p.add_subparsers(dest="command")

    sub.add_parser("test-self", help="Run offline isolation and safety self-tests (0 GPU calls).")
    sub.add_parser("usage", help="Check colab-alt compute unit balance and burn rate.")
    sub.add_parser("sessions", help="List active colab-alt VM sessions.")

    p_start = sub.add_parser("start", help="Provision a named colab-alt VM (blocks G4 --high-mem).")
    p_start.add_argument("-s", "--session", required=True)
    p_start.add_argument("--gpu", choices=sorted(ALLOWED_GPUS), default=None)
    p_start.add_argument("--high-mem", action="store_true")

    p_exec = sub.add_parser("exec", help="Execute a Python file or snippet on a colab-alt VM.")
    p_exec.add_argument("-s", "--session", required=True)
    grp = p_exec.add_mutually_exclusive_group(required=True)
    grp.add_argument("-f", "--file", dest="script_file")
    grp.add_argument("--code")
    p_exec.add_argument("--timeout", type=float, default=120.0)

    p_up = sub.add_parser("upload", help="Upload a local file to a colab-alt VM.")
    p_up.add_argument("-s", "--session", required=True)
    p_up.add_argument("local_path")
    p_up.add_argument("remote_path")

    p_dn = sub.add_parser("download", help="Download a remote file from a colab-alt VM.")
    p_dn.add_argument("-s", "--session", required=True)
    p_dn.add_argument("remote_path")
    p_dn.add_argument("local_path")

    p_stop = sub.add_parser("stop", help="Stop and release a colab-alt VM.")
    p_stop.add_argument("-s", "--session", required=True)

    p_disk = sub.add_parser("disk-check", help="Verify remote /content disk headroom (<236 GB).")
    p_disk.add_argument("-s", "--session", required=True)
    p_disk.add_argument("--remote-path", default="/content")
    p_disk.add_argument("--planned-gb", type=float, default=0.0)
    p_disk.add_argument("--min-free-gb", type=float, default=20.0)

    p_hf = sub.add_parser(
        "hf-push-safe",
        help="Push remote folder to public HF repo via ephemeral /content/hf_token with guaranteed cleanup.",
    )
    p_hf.add_argument("-s", "--session", required=True)
    p_hf.add_argument("--repo-id", required=True)
    p_hf.add_argument("--remote-dir", required=True)
    p_hf.add_argument("--path-in-repo", required=True)
    p_hf.add_argument("--commit-message", default="Sync PiMini experiment artifacts")
    p_hf.add_argument("--private", action="store_true", default=False)

    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.self_test or args.command == "test-self":
        report = run_self_test()
        print(json.dumps(report, indent=2))
        return 0

    if not args.command:
        parser.print_help()
        return 2

    if args.command in ("usage", "sessions"):
        res = _run_argv(build_colab_argv(args.command))
        return res.returncode

    if args.command == "start":
        res = _run_argv(build_start_argv(args.session, gpu=args.gpu, high_mem=args.high_mem))
        return res.returncode

    if args.command == "exec":
        if args.script_file:
            res = _run_argv(build_exec_argv(args.session, script_file=args.script_file, timeout=args.timeout))
        else:
            res = _run_argv(build_exec_argv(args.session, timeout=args.timeout), input_text=args.code)
        return res.returncode

    if args.command == "upload":
        res = _run_argv(build_upload_argv(args.session, args.local_path, args.remote_path))
        return res.returncode

    if args.command == "download":
        res = _run_argv(build_download_argv(args.session, args.remote_path, args.local_path))
        return res.returncode

    if args.command == "stop":
        res = _run_argv(build_stop_argv(args.session))
        return res.returncode

    if args.command == "disk-check":
        report = run_disk_check(
            args.session,
            remote_path=args.remote_path,
            planned_gb=args.planned_gb,
            min_free_gb=args.min_free_gb,
        )
        print(json.dumps(report.__dict__, indent=2))
        return 0 if report.within_budget else 1

    if args.command == "hf-push-safe":
        receipt = hf_push_safe(
            args.session,
            args.repo_id,
            args.remote_dir,
            path_in_repo=args.path_in_repo,
            commit_message=args.commit_message,
            private=args.private,
        )
        print(json.dumps(receipt, indent=2))
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
