from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from pimini.timeutil import CST, iso_cst, now_cst


def _measure_rss_mb(pid: int) -> float | None:
    try:
        res = subprocess.run(
            ["ps", "-o", "rss=", "-p", str(int(pid))],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if res.returncode != 0 or not res.stdout.strip():
            return None
        return round(int(res.stdout.strip()) / 1024.0, 2)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def is_on_ac_power() -> bool:
    """Check macOS AC power via pmset; default True on non-battery/Linux hosts."""
    if sys.platform != "darwin":
        return True
    try:
        res = subprocess.run(
            ["pmset", "-g", "batt"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        out = (res.stdout or "") + (res.stderr or "")
        if "Battery Power" in out:
            return False
        if "AC Power" in out:
            return True
        return True
    except (OSError, subprocess.SubprocessError):
        return True


class FileChangeFilter:
    """Zero-LLM deterministic SHA-256 change detector for watched files/directories."""

    def __init__(self, state_path: Path | str) -> None:
        self.state_path = Path(state_path)
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self._hashes: dict[str, str] = self._load()

    def _load(self) -> dict[str, str]:
        if not self.state_path.exists():
            return {}
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def _save(self) -> None:
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._hashes, ensure_ascii=False, sort_keys=True, indent=2), encoding="utf-8")
        os.replace(tmp, self.state_path)

    @staticmethod
    def _scan_paths(paths: list[Path]) -> dict[str, str]:
        digest_map: dict[str, str] = {}
        for root in paths:
            if not root.exists():
                continue
            if root.is_file():
                digest_map[str(root.resolve())] = hashlib.sha256(root.read_bytes()).hexdigest()
                continue
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = sorted(d for d in dirnames if d not in {".git", ".venv", "__pycache__", "node_modules"})
                for fn in sorted(filenames):
                    fp = Path(dirpath) / fn
                    if fp.is_symlink() or not fp.is_file():
                        continue
                    try:
                        digest_map[str(fp.resolve())] = hashlib.sha256(fp.read_bytes()).hexdigest()
                    except OSError:
                        continue
        return digest_map

    def detect_changes(self, watch_paths: list[Path | str], scope_key: str = "default") -> dict[str, list[str]]:
        current = self._scan_paths([Path(p) for p in watch_paths])
        prefix = f"{scope_key}::"
        prev = {k[len(prefix) :]: v for k, v in self._hashes.items() if k.startswith(prefix)}

        added = sorted(k for k in current if k not in prev)
        removed = sorted(k for k in prev if k not in current)
        modified = sorted(k for k in current if k in prev and prev[k] != current[k])

        if added or removed or modified or not prev:
            for k in list(self._hashes):
                if k.startswith(prefix):
                    del self._hashes[k]
            for k, v in current.items():
                self._hashes[prefix + k] = v
            self._save()

        return {"added": added, "modified": modified, "removed": removed}

    def has_changes(self, watch_paths: list[Path | str], scope_key: str = "default") -> bool:
        diff = self.detect_changes(watch_paths, scope_key=scope_key)
        return bool(diff["added"] or diff["modified"] or diff["removed"])


@dataclass
class DaemonConfig:
    state_dir: Path
    workspace_dir: Path
    poll_interval_s: float = 1.0
    require_ac_for_periodic: bool = True
    model: str = "local"
    sandbox_mode: str = "seatbelt"


class TierMinus1Daemon:
    """Always-on <25 MB Tier -1 event supervisor with 0-LLM pre-filter and idle LLM reaper."""

    def __init__(
        self,
        config: DaemonConfig | None = None,
        supervisor: Any = None,
        task_executor: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        ac_power_fn: Callable[[], bool] = is_on_ac_power,
        *,
        state_dir: Path | str | None = None,
        workspace_dir: Path | str | None = None,
        poll_interval_s: float = 1.0,
        require_ac_for_periodic: bool = True,
        model: str = "local",
        sandbox_mode: str = "seatbelt",
    ) -> None:
        if config is None:
            if state_dir is None or workspace_dir is None:
                raise ValueError("either config or both state_dir and workspace_dir must be provided")
            config = DaemonConfig(
                state_dir=Path(state_dir),
                workspace_dir=Path(workspace_dir),
                poll_interval_s=poll_interval_s,
                require_ac_for_periodic=require_ac_for_periodic,
                model=model,
                sandbox_mode=sandbox_mode,
            )
        self.config = config
        self.state_dir = Path(config.state_dir)
        self.workspace_dir = Path(config.workspace_dir)
        self.events_dir = self.state_dir / "events"
        self.processed_dir = self.state_dir / "events_done"
        self.reports_dir = self.state_dir / "reports"
        for d in (self.state_dir, self.events_dir, self.processed_dir, self.reports_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.status_path = self.state_dir / "daemon_status.json"
        self.pid_path = self.state_dir / "daemon.pid"
        self.periodic_state_path = self.state_dir / "periodic_runs.json"
        self.change_filter = FileChangeFilter(self.state_dir / "watch_hashes.json")
        self.supervisor = supervisor
        self.task_executor = task_executor
        self.ac_power_fn = ac_power_fn
        self._stop_requested = False
        self._processed_count = 0
        self._skipped_no_change = 0
        self._deferred_battery = 0

    def _load_periodic_state(self) -> dict[str, float]:
        if not self.periodic_state_path.exists():
            return {}
        try:
            data = json.loads(self.periodic_state_path.read_text(encoding="utf-8"))
            return {k: float(v) for k, v in data.items()} if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError, ValueError):
            return {}

    def _save_periodic_state(self, state: dict[str, float]) -> None:
        tmp = self.periodic_state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
        os.replace(tmp, self.periodic_state_path)

    def _default_execute(self, event: dict[str, Any]) -> dict[str, Any]:
        # Lazy import keeps daemon idle RSS below 25 MB until an LLM task actually fires.
        from pimini.api import run_task

        if self.supervisor is None:
            return {"status": "no_llm_configured", "event_id": event.get("id")}
        base_url, api_key, cold_s = self.supervisor.ensure_running()
        try:
            res = run_task(
                workspace_dir=Path(event.get("workspace_dir") or self.workspace_dir),
                state_dir=self.state_dir,
                prompt=str(event.get("prompt", "")),
                llm_base_url=base_url,
                model=str(event.get("model") or self.config.model),
                api_key=api_key,
                sandbox_mode=str(event.get("sandbox_mode") or self.config.sandbox_mode),
            )
            self.supervisor.touch()
            out = res.to_dict()
            out["cold_start_s"] = cold_s
            return out
        except Exception as exc:
            return {"error": str(exc)}

    def write_daily_memory_diff(self) -> Path | None:
        mem_db = self.state_dir / "memory" / "memory.db"
        if not mem_db.exists():
            return None
        from pimini.memory.store import MemoryStore

        store = MemoryStore(self.state_dir)
        diff = store.memory_diff()
        report_path = self.reports_dir / "daily_memory_diff.md"
        header = f"# PiMini Daily Memory Diff ({iso_cst()})\n\n"
        body = f"```diff\n{diff}\n```\n" if diff.strip() else "No changes since last approved baseline.\n"
        report_path.write_text(header + body, encoding="utf-8")
        return report_path

    def write_status(self) -> dict[str, Any]:
        pid = os.getpid()
        status = {
            "pid": pid,
            "rss_mb": _measure_rss_mb(pid),
            "on_ac_power": self.ac_power_fn(),
            "processed_events": self._processed_count,
            "skipped_no_change": self._skipped_no_change,
            "deferred_battery": self._deferred_battery,
            "llama_server": self.supervisor.status() if self.supervisor is not None else {"running": False, "pid": None},
            "updated_at_cst": iso_cst(),
        }
        tmp = self.status_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.status_path)
        return status

    def run_once(self) -> dict[str, Any]:
        now = now_cst()
        now_ts = time.time()
        periodic_runs = self._load_periodic_state()
        executed: list[dict[str, Any]] = []

        for ev_file in sorted(self.events_dir.glob("*.json")):
            try:
                ev = json.loads(ev_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(ev, dict):
                continue

            kind = str(ev.get("kind", "immediate")).lower()
            urgent = bool(ev.get("urgent", kind == "immediate"))
            ev_id = str(ev.get("id") or ev_file.stem)

            if kind == "one-shot":
                sched = ev.get("schedule_at_cst")
                if sched:
                    try:
                        due = datetime.fromisoformat(str(sched))
                        if due.tzinfo is None:
                            due = due.replace(tzinfo=CST)
                        if now < due:
                            continue
                    except ValueError:
                        continue
            elif kind == "periodic":
                interval_s = float(ev.get("interval_s", 3600.0))
                last_ts = periodic_runs.get(ev_id, 0.0)
                if (now_ts - last_ts) < interval_s:
                    continue
                if self.config.require_ac_for_periodic and not urgent and not self.ac_power_fn():
                    self._deferred_battery += 1
                    continue

            watch_paths = ev.get("watch_paths")
            if isinstance(watch_paths, list) and watch_paths:
                if not self.change_filter.has_changes(watch_paths, scope_key=ev_id):
                    self._skipped_no_change += 1
                    if kind == "periodic":
                        periodic_runs[ev_id] = now_ts
                        self._save_periodic_state(periodic_runs)
                    else:
                        ev_file.rename(self.processed_dir / f"{ev_file.stem}.skipped.json")
                    continue

            executor = self.task_executor or self._default_execute
            result = executor(ev)
            self._processed_count += 1
            executed.append({"event_id": ev_id, "kind": kind, "result": result})

            out_receipt = self.processed_dir / f"{ev_id}.{int(now_ts)}.result.json"
            out_receipt.write_text(
                json.dumps({"event": ev, "result": result, "finished_at_cst": iso_cst()}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            if kind == "periodic":
                periodic_runs[ev_id] = now_ts
                self._save_periodic_state(periodic_runs)
            else:
                ev_file.unlink(missing_ok=True)

        reaped = self.supervisor.maybe_reap_idle() if self.supervisor is not None else False
        status = self.write_status()
        return {"executed": executed, "reaped_llama": reaped, "status": status}

    def tick(self) -> dict[str, Any]:
        return self.run_once()

    def serve_forever(self, max_ticks: int | None = None) -> None:
        self._stop_requested = False
        self.pid_path.write_text(str(os.getpid()), encoding="utf-8")

        def _handle_stop(signum: int, _frame: Any) -> None:
            self._stop_requested = True

        prev_term = signal.signal(signal.SIGTERM, _handle_stop)
        prev_int = signal.signal(signal.SIGINT, _handle_stop)
        ticks = 0
        try:
            self.write_status()
            while not self._stop_requested:
                self.run_once()
                ticks += 1
                if max_ticks is not None and ticks >= max_ticks:
                    break
                time.sleep(max(0.05, float(self.config.poll_interval_s)))
        finally:
            if self.supervisor is not None:
                self.supervisor.stop()
            self.pid_path.unlink(missing_ok=True)
            signal.signal(signal.SIGTERM, prev_term)
            signal.signal(signal.SIGINT, prev_int)


TierMinusOneDaemon = TierMinus1Daemon

