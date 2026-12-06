from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

from pimini.core.killswitch import KillSwitch


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def test_killswitch_sigkills_process_group_via_unix_socket(work_root: Path) -> None:
    ks = KillSwitch(work_root)
    sock_path = ks.start_socket_listener()
    assert sock_path is not None and sock_path.exists()

    # Spawn a leader process that spawns a grandchild so we verify full process-group SIGKILL.
    child_code = (
        "import subprocess, sys, time; "
        "g = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
        "print(g.pid, flush=True); "
        "time.sleep(60)"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", child_code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        assert proc.stdout is not None
        grandchild_pid = int(proc.stdout.readline().strip())
        ks.register_process(proc.pid, pgid=proc.pid, label="rogue-worker")
        assert _pid_alive(proc.pid)
        assert _pid_alive(grandchild_pid)

        res = ks.send_remote_kill()
        assert res["transport"] == "unix_socket"
        assert any(k["pgid"] == proc.pid for k in res["killed"])

        proc.wait(timeout=3.0)
        # Allow kernel brief moment to reap grandchild after pgid SIGKILL.
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and _pid_alive(grandchild_pid):
            time.sleep(0.05)
        assert not _pid_alive(proc.pid)
        assert not _pid_alive(grandchild_pid)
    finally:
        ks.stop_socket_listener()
        if proc.poll() is None:
            proc.kill()


def test_killswitch_lockfile_fallback_without_socket(work_root: Path) -> None:
    ks = KillSwitch(work_root)
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        start_new_session=True,
    )
    try:
        ks.register_process(proc.pid, pgid=proc.pid, label="stuck-job")
        res = ks.send_remote_kill()
        assert res["transport"] == "lockfile_fallback"
        proc.wait(timeout=3.0)
        assert proc.returncode == -9
        assert ks.list_registered() == []
    finally:
        if proc.poll() is None:
            proc.kill()
