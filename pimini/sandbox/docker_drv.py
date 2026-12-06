from __future__ import annotations

import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

from pimini.core.killswitch import KillSwitch
from pimini.sandbox.policy import PolicyError, SandboxPolicy, check_forbidden_mount
from pimini.sandbox.seatbelt import ExecResult, _truncate_bytes


def is_docker_available() -> bool:
    if not shutil.which("docker"):
        return False
    try:
        res = subprocess.run(
            ["docker", "info"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=3.0,
            check=False,
        )
        return res.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def is_bwrap_available() -> bool:
    return shutil.which("bwrap") is not None


def build_docker_command(
    policy: SandboxPolicy,
    command: str | list[str],
    *,
    image: str = "pimini-sandbox:latest",
    memory: str = "4g",
    cpus: str = "4",
    pids_limit: int = 256,
) -> list[str]:
    ws = check_forbidden_mount(policy.workspace_dir)
    st = check_forbidden_mount(policy.staging_dir)
    if policy.allow_network:
        raise PolicyError("hardened Docker driver forbids network access by default")

    argv = [
        "docker",
        "run",
        "--rm",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges:true",
        "--network=none",
        "--read-only",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid",
        f"--pids-limit={int(pids_limit)}",
        f"--memory={memory}",
        f"--cpus={cpus}",
        "-e",
        "TZ=Asia/Shanghai",
        "-v",
        f"{ws}:/workspace:ro",
        "-v",
        f"{st}:/staging:rw",
        "-w",
        "/workspace",
        image,
    ]
    if isinstance(command, str):
        argv.extend(["/bin/sh", "-c", command])
    else:
        argv.extend(list(command))
    return argv


def build_bwrap_command(
    policy: SandboxPolicy,
    command: str | list[str],
) -> list[str]:
    ws = check_forbidden_mount(policy.workspace_dir)
    st = check_forbidden_mount(policy.staging_dir)
    argv = [
        "bwrap",
        "--die-with-parent",
        "--new-session",
        "--unshare-pid",
        "--unshare-ipc",
        "--unshare-uts",
    ]
    if not policy.allow_network:
        argv.append("--unshare-net")
    for sys_dir in ("/usr", "/bin", "/lib", "/lib64"):
        if Path(sys_dir).exists():
            argv.extend(["--ro-bind", sys_dir, sys_dir])
    argv.extend(
        [
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--tmpfs",
            "/tmp",
            "--ro-bind",
            ws,
            "/workspace",
            "--bind",
            st,
            "/staging",
            "--chdir",
            "/workspace",
            "--setenv",
            "HOME",
            "/staging",
            "--setenv",
            "TZ",
            "Asia/Shanghai",
            "--",
        ]
    )
    if isinstance(command, str):
        argv.extend(["/bin/sh", "-c", command])
    else:
        argv.extend(list(command))
    return argv


def _run_subprocess(
    argv: list[str],
    policy: SandboxPolicy,
    mode_label: str,
    killswitch: KillSwitch | None = None,
) -> ExecResult:
    Path(policy.staging_dir).mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    proc = subprocess.Popen(
        argv,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    if killswitch is not None:
        killswitch.register_process(proc.pid, pgid=proc.pid, label=f"{mode_label}-cmd")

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
        sandbox_mode=mode_label,
    )


def run_in_docker(
    policy: SandboxPolicy,
    command: str | list[str],
    *,
    image: str = "pimini-sandbox:latest",
    killswitch: KillSwitch | None = None,
) -> ExecResult:
    if not is_docker_available():
        raise PolicyError("Docker daemon is not running or docker CLI is unavailable")
    argv = build_docker_command(policy, command, image=image)
    return _run_subprocess(argv, policy, "docker", killswitch=killswitch)


def run_in_bwrap(
    policy: SandboxPolicy,
    command: str | list[str],
    *,
    killswitch: KillSwitch | None = None,
) -> ExecResult:
    if not is_bwrap_available():
        raise PolicyError("bubblewrap (bwrap) is unavailable on this host")
    argv = build_bwrap_command(policy, command)
    return _run_subprocess(argv, policy, "bwrap", killswitch=killswitch)
