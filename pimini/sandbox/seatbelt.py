from __future__ import annotations

import os
import platform
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from pimini.core.killswitch import KillSwitch
from pimini.sandbox.policy import PolicyError, SandboxPolicy, canonical_path

SANDBOX_EXEC_BIN = "/usr/bin/sandbox-exec"

_SYSTEM_READ_ROOTS = (
    "/bin",
    "/sbin",
    "/usr/bin",
    "/usr/sbin",
    "/usr/lib",
    "/usr/libexec",
    "/usr/share",
    "/System",
    "/Library/Frameworks",
    "/Library/Preferences",
    "/dev",
    "/private/var/select",
    "/private/var/db",
    "/private/etc/localtime",
)


@dataclass(frozen=True)
class ExecResult:
    exit_code: int
    stdout: str
    stderr: str
    truncated: bool
    duration_ms: float
    timed_out: bool = False
    sandbox_mode: str = "seatbelt"


def is_seatbelt_available() -> bool:
    return platform.system() == "Darwin" and Path(SANDBOX_EXEC_BIN).is_file()


def _sbpl_quote(path: str) -> str:
    if any(ch in path for ch in ('"', "\\", "\n", "\r", "\x00")):
        raise PolicyError(f"unsafe characters for Seatbelt profile path: {path!r}")
    return f'"{path}"'


def generate_seatbelt_profile(
    policy: SandboxPolicy,
    extra_ro_roots: tuple[str, ...] = (),
) -> str:
    """Build deny-default macOS Seatbelt profile with realpath canonicalization and file-map-executable."""
    lines: list[str] = [
        "(version 1)",
        "(deny default)",
        "(allow process-exec process-fork signal)",
        "(allow sysctl-read)",
        "(allow mach-lookup)",
        # Required by dyld on macOS 27.x; omitting causes immediate SIGABRT (exit 134).
        "(allow file-map-executable)",
        "(allow file-read-metadata)",
        # Required by /bin/sh startup on macOS 27.x; literal "/" grants no child directory access.
        '(allow file-read* (literal "/"))',
    ]

    ro_candidates: list[str] = []
    for root in (*_SYSTEM_READ_ROOTS, *extra_ro_roots, *policy.read_paths):
        real = canonical_path(root)
        if real not in ro_candidates:
            ro_candidates.append(real)

    for path in ro_candidates:
        q = _sbpl_quote(path)
        if Path(path).is_file():
            lines.append(f"(allow file-read* (literal {q}))")
        else:
            lines.append(f"(allow file-read* (subpath {q}))")

    lines.append('(allow file-write* (literal "/dev/null") (literal "/dev/tty"))')
    for wpath in policy.write_paths:
        real = canonical_path(wpath)
        lines.append(f"(allow file-write* (subpath {_sbpl_quote(real)}))")

    if policy.allow_network:
        lines.append("(allow network*)")
    else:
        lines.append("(deny network*)")

    # SBPL last-rule-wins: place explicit denies after allows so denied paths always override.
    for dpath in policy.denied_paths:
        real = canonical_path(dpath)
        q = _sbpl_quote(real)
        if Path(real).is_file():
            lines.append(f"(deny file-read* (literal {q}))")
            lines.append(f"(deny file-write* (literal {q}))")
        else:
            lines.append(f"(deny file-read* (subpath {q}))")
            lines.append(f"(deny file-write* (subpath {q}))")

    return "\n".join(lines) + "\n"


def _minimal_env(policy: SandboxPolicy) -> dict[str, str]:
    return {
        "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "TZ": "Asia/Shanghai",
        # Point HOME and TMPDIR to staging so tools never read or write the host home directory.
        "HOME": policy.staging_dir,
        "TMPDIR": policy.staging_dir,
        "PIMINI_WORKSPACE": policy.workspace_dir,
        "PIMINI_STAGING": policy.staging_dir,
    }


def _truncate_bytes(data: bytes, max_bytes: int) -> tuple[str, bool]:
    if len(data) <= max_bytes:
        return data.decode("utf-8", errors="replace"), False
    return data[:max_bytes].decode("utf-8", errors="replace"), True


def run_in_seatbelt(
    policy: SandboxPolicy,
    command: str | list[str],
    *,
    cwd: str | Path | None = None,
    extra_ro_roots: tuple[str, ...] = (),
    killswitch: KillSwitch | None = None,
) -> ExecResult:
    if not is_seatbelt_available():
        raise PolicyError("macOS sandbox-exec is unavailable on this host")

    Path(policy.staging_dir).mkdir(parents=True, exist_ok=True)
    profile = generate_seatbelt_profile(policy, extra_ro_roots=extra_ro_roots)
    if isinstance(command, str):
        cmd_argv = ["/bin/sh", "-c", command]
    else:
        cmd_argv = list(command)
    full_argv = [SANDBOX_EXEC_BIN, "-p", profile, *cmd_argv]
    run_cwd = canonical_path(cwd) if cwd is not None else policy.workspace_dir

    t0 = time.monotonic()
    proc = subprocess.Popen(
        full_argv,
        cwd=run_cwd,
        env=_minimal_env(policy),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    if killswitch is not None:
        killswitch.register_process(proc.pid, pgid=proc.pid, label="seatbelt-cmd")

    timed_out = False
    try:
        out_b, err_b = proc.communicate(timeout=policy.max_wall_clock_s)
        exit_code = int(proc.returncode if proc.returncode is not None else -1)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        out_b, err_b = proc.communicate()
        exit_code = 124
    finally:
        if killswitch is not None:
            killswitch.unregister_process(proc.pid)

    dt_ms = (time.monotonic() - t0) * 1000.0
    stdout, trunc_out = _truncate_bytes(out_b, policy.max_output_bytes)
    stderr, trunc_err = _truncate_bytes(err_b, policy.max_output_bytes)
    return ExecResult(
        exit_code=exit_code,
        stdout=stdout,
        stderr=stderr,
        truncated=trunc_out or trunc_err,
        duration_ms=dt_ms,
        timed_out=timed_out,
        sandbox_mode="seatbelt",
    )


def run_in_isolated_dir(
    policy: SandboxPolicy,
    command: str | list[str],
    *,
    cwd: str | Path | None = None,
    killswitch: KillSwitch | None = None,
) -> ExecResult:
    """Fallback executor for Linux/Colab eval inside an isolated temp dir (relies on host approval gate)."""
    Path(policy.staging_dir).mkdir(parents=True, exist_ok=True)
    cmd_argv = ["/bin/sh", "-c", command] if isinstance(command, str) else list(command)
    run_cwd = canonical_path(cwd) if cwd is not None else policy.workspace_dir

    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd_argv,
        cwd=run_cwd,
        env=_minimal_env(policy),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    if killswitch is not None:
        killswitch.register_process(proc.pid, pgid=proc.pid, label="isolated-cmd")

    timed_out = False
    try:
        out_b, err_b = proc.communicate(timeout=policy.max_wall_clock_s)
        exit_code = int(proc.returncode if proc.returncode is not None else -1)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        out_b, err_b = proc.communicate()
        exit_code = 124
    finally:
        if killswitch is not None:
            killswitch.unregister_process(proc.pid)

    dt_ms = (time.monotonic() - t0) * 1000.0
    stdout, trunc_out = _truncate_bytes(out_b, policy.max_output_bytes)
    stderr, trunc_err = _truncate_bytes(err_b, policy.max_output_bytes)
    return ExecResult(
        exit_code=exit_code,
        stdout=stdout,
        stderr=stderr,
        truncated=trunc_out or trunc_err,
        duration_ms=dt_ms,
        timed_out=timed_out,
        sandbox_mode="none_isolated_dir",
    )


def python_ro_roots() -> tuple[str, ...]:
    """Explicit read-only roots needed only when a sandboxed test explicitly invokes Python."""
    roots = [sys.prefix, sys.base_prefix, os.path.dirname(os.path.realpath(sys.executable))]
    home = canonical_path(Path.home())
    safe: list[str] = []
    for r in roots:
        real = canonical_path(r)
        # Never expose the whole home directory; allow only specific runtime subpaths if under home.
        if real == home or real == "/":
            continue
        if real not in safe:
            safe.append(real)
    # Include homebrew prefix if python links dylibs from there.
    brew = shutil.which("brew")
    if brew:
        brew_prefix = canonical_path(Path(brew).resolve().parent.parent)
        if brew_prefix not in safe and brew_prefix != home:
            safe.append(brew_prefix)
    return tuple(safe)
