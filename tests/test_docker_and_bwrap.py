from __future__ import annotations

from pathlib import Path

import pytest

from pimini.sandbox.docker_drv import build_bwrap_command, build_docker_command
from pimini.sandbox.policy import PolicyError, SandboxPolicy, check_forbidden_mount


def test_docker_command_enforces_hardening_flags(work_root: Path) -> None:
    ws = work_root / "ws"
    st = work_root / "st"
    ws.mkdir()
    st.mkdir()
    policy = SandboxPolicy(mode="docker", workspace_dir=str(ws), staging_dir=str(st), allow_network=False)
    argv = build_docker_command(policy, "ls -la")

    assert argv[:3] == ["docker", "run", "--rm"]
    for flag in (
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges:true",
        "--network=none",
        "--read-only",
        "--pids-limit=256",
        "--memory=4g",
        "--cpus=4",
        "/tmp:rw,noexec,nosuid",
    ):
        assert flag in argv
    assert f"{policy.workspace_dir}:/workspace:ro" in argv
    assert f"{policy.staging_dir}:/staging:rw" in argv


def test_docker_refuses_broad_host_mounts(work_root: Path) -> None:
    home = Path.home()
    for bad in ("/", "/Users", str(home), str(home / "Desktop"), str(home / "Documents"), str(home / "workspace")):
        with pytest.raises(PolicyError):
            check_forbidden_mount(bad)

    ws = work_root / "ws"
    st = work_root / "st"
    ws.mkdir()
    st.mkdir()
    net_policy = SandboxPolicy(mode="docker", workspace_dir=str(ws), staging_dir=str(st), allow_network=True)
    with pytest.raises(PolicyError):
        build_docker_command(net_policy, "echo hi")


def test_bwrap_profile_unshares_network_and_binds_ro(work_root: Path) -> None:
    ws = work_root / "ws"
    st = work_root / "st"
    ws.mkdir()
    st.mkdir()
    policy = SandboxPolicy(mode="bwrap", workspace_dir=str(ws), staging_dir=str(st), allow_network=False)
    argv = build_bwrap_command(policy, "ls")
    assert argv[0] == "bwrap"
    assert "--unshare-net" in argv
    assert "--die-with-parent" in argv
    idx = argv.index("--ro-bind")
    assert idx >= 0
    assert policy.workspace_dir in argv
    assert policy.staging_dir in argv
