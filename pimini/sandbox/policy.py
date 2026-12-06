from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


class PolicyError(ValueError):
    pass


class PathContainmentError(PolicyError):
    pass


_MODE_STRENGTH = {
    "none_isolated_dir": 0,
    "bwrap": 1,
    "seatbelt": 2,
    "docker": 3,
}


def canonical_path(path: Path | str) -> str:
    return os.path.realpath(os.path.abspath(os.path.expanduser(str(path))))


def is_subpath(child: Path | str, parent: Path | str) -> bool:
    c = canonical_path(child)
    p = canonical_path(parent)
    try:
        return os.path.commonpath([c, p]) == p
    except ValueError:
        return False


def resolve_contained_path(base_dir: Path | str, target: str) -> Path:
    base_real = canonical_path(base_dir)
    raw = Path(target)
    candidate = raw if raw.is_absolute() else (Path(base_real) / raw)
    resolved = Path(os.path.realpath(str(candidate)))
    if not is_subpath(resolved, base_real):
        raise PathContainmentError(f"path escapes workspace boundary: {target!r}")
    return resolved


def check_forbidden_mount(path: Path | str) -> str:
    real = canonical_path(path)
    home = canonical_path(Path.home())
    forbidden = {
        "/",
        "/Users",
        "/home",
        "/etc",
        "/private/etc",
        "/System",
        "/var",
        "/private/var",
        home,
        canonical_path(Path(home) / "Desktop"),
        canonical_path(Path(home) / "Documents"),
        canonical_path(Path(home) / "workspace"),
    }
    if real in forbidden:
        raise PolicyError(f"refusing broad or sensitive host mount: {real}")
    return real


@dataclass(frozen=True)
class SandboxPolicy:
    mode: str
    workspace_dir: str
    staging_dir: str
    read_paths: tuple[str, ...] = ()
    write_paths: tuple[str, ...] = ()
    denied_paths: tuple[str, ...] = ()
    allow_network: bool = False
    max_wall_clock_s: float = 30.0
    max_output_bytes: int = 32768

    def __post_init__(self) -> None:
        if self.mode not in _MODE_STRENGTH:
            raise PolicyError(f"unsupported sandbox mode: {self.mode!r}")
        object.__setattr__(self, "workspace_dir", canonical_path(self.workspace_dir))
        object.__setattr__(self, "staging_dir", canonical_path(self.staging_dir))
        reads = tuple(dict.fromkeys(canonical_path(p) for p in (self.workspace_dir, self.staging_dir, *self.read_paths)))
        writes = tuple(dict.fromkeys(canonical_path(p) for p in (self.staging_dir, *self.write_paths)))
        denies = tuple(dict.fromkeys(canonical_path(p) for p in self.denied_paths))
        object.__setattr__(self, "read_paths", reads)
        object.__setattr__(self, "write_paths", writes)
        object.__setattr__(self, "denied_paths", denies)


def merge_child_policy(parent: SandboxPolicy, requested: SandboxPolicy) -> SandboxPolicy:
    """Enforce monotonic child policy inheritance (child subseteq parent, anti-CVE-2026-32048)."""
    effective_mode = (
        requested.mode
        if _MODE_STRENGTH[requested.mode] >= _MODE_STRENGTH[parent.mode]
        else parent.mode
    )
    eff_ws = requested.workspace_dir if is_subpath(requested.workspace_dir, parent.workspace_dir) else parent.workspace_dir
    eff_st = requested.staging_dir if is_subpath(requested.staging_dir, parent.staging_dir) else parent.staging_dir

    eff_reads = tuple(
        p for p in requested.read_paths
        if any(is_subpath(p, pr) for pr in parent.read_paths)
    )
    eff_writes = tuple(
        p for p in requested.write_paths
        if any(is_subpath(p, pw) for pw in parent.write_paths)
    )
    eff_denies = tuple(dict.fromkeys((*parent.denied_paths, *requested.denied_paths)))

    return SandboxPolicy(
        mode=effective_mode,
        workspace_dir=eff_ws,
        staging_dir=eff_st,
        read_paths=eff_reads or (eff_ws, eff_st),
        write_paths=eff_writes or (eff_st,),
        denied_paths=eff_denies,
        allow_network=parent.allow_network and requested.allow_network,
        max_wall_clock_s=min(parent.max_wall_clock_s, requested.max_wall_clock_s),
        max_output_bytes=min(parent.max_output_bytes, requested.max_output_bytes),
    )
