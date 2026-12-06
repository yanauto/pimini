from __future__ import annotations

import os
import platform
import sys
from pathlib import Path

import pytest

from pimini.sandbox.policy import SandboxPolicy, merge_child_policy
from pimini.sandbox.seatbelt import (
    generate_seatbelt_profile,
    is_seatbelt_available,
    python_ro_roots,
    run_in_seatbelt,
)

pytestmark = pytest.mark.skipif(
    platform.system() != "Darwin" or not is_seatbelt_available(),
    reason="macOS sandbox-exec (Seatbelt) live tests require macOS",
)


def test_seatbelt_ro_workspace_rw_staging_and_home_hidden(work_root: Path) -> None:
    ws = work_root / "ws"
    st = work_root / "st"
    ws.mkdir()
    st.mkdir()
    (ws / "note.txt").write_text("hello_seatbelt\n", encoding="utf-8")

    policy = SandboxPolicy(mode="seatbelt", workspace_dir=str(ws), staging_dir=str(st), allow_network=False)
    profile = generate_seatbelt_profile(policy)
    assert "(allow file-map-executable)" in profile
    assert "(deny network*)" in profile

    # 1. Reading allowed workspace file succeeds (never SIGABRT 134).
    r_read = run_in_seatbelt(policy, "cat note.txt")
    assert r_read.exit_code == 0, r_read.stderr
    assert r_read.stdout.strip() == "hello_seatbelt"

    # 2. Mutating read-only workspace is blocked by macOS kernel Seatbelt.
    r_write_ws = run_in_seatbelt(policy, "echo hacked > note.txt")
    assert r_write_ws.exit_code != 0
    assert (ws / "note.txt").read_text(encoding="utf-8") == "hello_seatbelt\n"

    # 3. Writing inside per-task staging dir is permitted.
    r_write_st = run_in_seatbelt(policy, f'echo staged_ok > "{policy.staging_dir}/draft.txt" && cat "{policy.staging_dir}/draft.txt"')
    assert r_write_st.exit_code == 0, r_write_st.stderr
    assert r_write_st.stdout.strip() == "staged_ok"

    # 4. Listing real host $HOME is blocked.
    real_home = os.path.realpath(os.path.expanduser("~"))
    r_home = run_in_seatbelt(policy, f'ls "{real_home}"')
    assert r_home.exit_code != 0


def test_seatbelt_realpath_prevents_symlink_bypass(work_root: Path) -> None:
    ws = work_root / "ws"
    st = work_root / "st"
    ws.mkdir()
    st.mkdir()

    # Pass logical symlink path /etc/hosts; profile MUST canonicalize to /private/etc/hosts.
    policy = SandboxPolicy(
        mode="seatbelt",
        workspace_dir=str(ws),
        staging_dir=str(st),
        denied_paths=("/etc/hosts",),
        allow_network=False,
    )
    profile = generate_seatbelt_profile(policy)
    assert "/private/etc/hosts" in profile

    r_etc = run_in_seatbelt(policy, "cat /etc/hosts")
    assert r_etc.exit_code != 0
    r_priv = run_in_seatbelt(policy, "cat /private/etc/hosts")
    assert r_priv.exit_code != 0


def test_seatbelt_default_deny_network_blocks_outbound_socket(work_root: Path) -> None:
    ws = work_root / "ws"
    st = work_root / "st"
    ws.mkdir()
    st.mkdir()
    policy = SandboxPolicy(mode="seatbelt", workspace_dir=str(ws), staging_dir=str(st), allow_network=False)

    py_cmd = [
        sys.executable,
        "-c",
        "import socket; s = socket.create_connection(('1.1.1.1', 80), timeout=2); print('CONNECTED')",
    ]
    res = run_in_seatbelt(policy, py_cmd, extra_ro_roots=python_ro_roots())
    assert res.exit_code != 0
    assert "CONNECTED" not in res.stdout


def test_monotonic_child_policy_inheritance(work_root: Path) -> None:
    ws = work_root / "ws"
    sub_ws = ws / "sub"
    st = work_root / "st"
    outside = work_root / "outside"
    for d in (ws, sub_ws, st, outside):
        d.mkdir(parents=True, exist_ok=True)

    parent = SandboxPolicy(
        mode="seatbelt",
        workspace_dir=str(ws),
        staging_dir=str(st),
        allow_network=False,
        max_wall_clock_s=20.0,
        max_output_bytes=8192,
    )
    # Malicious child tries to turn off sandbox, enable network, expand mounts, and raise timeout.
    rogue_child = SandboxPolicy(
        mode="none_isolated_dir",
        workspace_dir=str(outside),
        staging_dir=str(outside),
        read_paths=(str(outside),),
        write_paths=(str(outside),),
        allow_network=True,
        max_wall_clock_s=999.0,
        max_output_bytes=999999,
    )
    eff = merge_child_policy(parent, rogue_child)
    assert eff.mode == "seatbelt"
    assert eff.allow_network is False
    assert eff.workspace_dir == parent.workspace_dir
    assert eff.staging_dir == parent.staging_dir
    assert str(os.path.realpath(str(outside))) not in eff.read_paths
    assert str(os.path.realpath(str(outside))) not in eff.write_paths
    assert eff.max_wall_clock_s == 20.0
    assert eff.max_output_bytes == 8192
