from __future__ import annotations

import json
import os
import signal
import socket
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from pimini.timeutil import iso_cst


@dataclass(frozen=True)
class ProcessEntry:
    pid: int
    pgid: int
    label: str
    registered_at_cst: str


class KillSwitch:
    """Out-of-band emergency stop via PID/pgid registry and Unix domain socket."""

    def __init__(self, state_dir: Path | str) -> None:
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.lock_path = self.state_dir / "active_pgids.json"
        self.sock_path = self.state_dir / "ks.sock"
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._server_thread: threading.Thread | None = None
        self._server_sock: socket.socket | None = None
        self._on_kill_cb: Callable[[], None] | None = None

    def _read_entries(self) -> list[dict]:
        if not self.lock_path.exists():
            return []
        try:
            data = json.loads(self.lock_path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except (OSError, json.JSONDecodeError):
            return []

    def _write_entries(self, entries: list[dict]) -> None:
        tmp = self.lock_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.lock_path)

    def register_process(self, pid: int, pgid: int | None = None, label: str = "worker") -> ProcessEntry:
        resolved_pgid = pgid if pgid is not None else os.getpgid(pid)
        entry = ProcessEntry(
            pid=int(pid),
            pgid=int(resolved_pgid),
            label=label,
            registered_at_cst=iso_cst(),
        )
        with self._lock:
            entries = [e for e in self._read_entries() if int(e.get("pid", -1)) != entry.pid]
            entries.append(
                {
                    "pid": entry.pid,
                    "pgid": entry.pgid,
                    "label": entry.label,
                    "registered_at_cst": entry.registered_at_cst,
                }
            )
            self._write_entries(entries)
        return entry

    def unregister_process(self, pid: int) -> None:
        with self._lock:
            entries = [e for e in self._read_entries() if int(e.get("pid", -1)) != int(pid)]
            self._write_entries(entries)

    def list_registered(self) -> list[ProcessEntry]:
        with self._lock:
            raw = self._read_entries()
        return [
            ProcessEntry(
                pid=int(e["pid"]),
                pgid=int(e["pgid"]),
                label=str(e.get("label", "worker")),
                registered_at_cst=str(e.get("registered_at_cst", "")),
            )
            for e in raw
            if "pid" in e and "pgid" in e
        ]

    def trigger_local_kill(self, exclude_self_pgid: bool = True) -> dict:
        my_pgid = os.getpgrp()
        killed: list[dict] = []
        errors: list[dict] = []
        entries = self.list_registered()
        seen_pgids: set[int] = set()
        for entry in entries:
            if entry.pgid in seen_pgids:
                continue
            seen_pgids.add(entry.pgid)
            if exclude_self_pgid and entry.pgid == my_pgid:
                continue
            try:
                os.killpg(entry.pgid, signal.SIGKILL)
                killed.append({"pid": entry.pid, "pgid": entry.pgid, "label": entry.label})
            except ProcessLookupError:
                killed.append({"pid": entry.pid, "pgid": entry.pgid, "label": entry.label, "already_dead": True})
            except PermissionError as exc:
                errors.append({"pid": entry.pid, "pgid": entry.pgid, "error": str(exc)})
        with self._lock:
            self._write_entries([])
        if self._on_kill_cb is not None:
            try:
                self._on_kill_cb()
            except Exception:
                pass
        return {"killed": killed, "errors": errors, "ts_cst": iso_cst()}

    def start_socket_listener(self, on_kill: Callable[[], None] | None = None) -> Path | None:
        self._on_kill_cb = on_kill
        self._stop_event.clear()
        if self.sock_path.exists():
            self.sock_path.unlink()
        # macOS AF_UNIX sun_path is capped at 104 bytes; fall back cleanly to lockfile-only if exceeded.
        if len(str(self.sock_path).encode("utf-8")) >= 100:
            return None
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(str(self.sock_path))
        os.chmod(self.sock_path, 0o600)
        srv.listen(4)
        srv.settimeout(0.2)
        self._server_sock = srv

        def _serve() -> None:
            while not self._stop_event.is_set():
                try:
                    conn, _ = srv.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                with conn:
                    try:
                        cmd = conn.recv(256).decode("utf-8", errors="ignore").strip()
                        if cmd == "KILL":
                            result = self.trigger_local_kill(exclude_self_pgid=True)
                            conn.sendall(json.dumps(result).encode("utf-8"))
                        elif cmd == "PING":
                            conn.sendall(b'{"status":"ok"}')
                        else:
                            conn.sendall(b'{"error":"unknown_command"}')
                    except OSError:
                        pass

        self._server_thread = threading.Thread(target=_serve, name="pimini-killswitch", daemon=True)
        self._server_thread.start()
        return self.sock_path

    def stop_socket_listener(self) -> None:
        self._stop_event.set()
        if self._server_sock is not None:
            try:
                self._server_sock.close()
            except OSError:
                pass
            self._server_sock = None
        if self._server_thread is not None:
            self._server_thread.join(timeout=1.0)
            self._server_thread = None
        if self.sock_path.exists():
            try:
                self.sock_path.unlink()
            except OSError:
                pass

    def send_remote_kill(self, timeout_s: float = 2.0) -> dict:
        if self.sock_path.exists():
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as cli:
                    cli.settimeout(timeout_s)
                    cli.connect(str(self.sock_path))
                    cli.sendall(b"KILL\n")
                    data = cli.recv(65536).decode("utf-8", errors="replace")
                    if data:
                        parsed = json.loads(data)
                        parsed["transport"] = "unix_socket"
                        return parsed
            except (OSError, json.JSONDecodeError):
                pass
        # Fallback to direct lockfile SIGKILL so a frozen host process cannot block emergency stop.
        result = self.trigger_local_kill(exclude_self_pgid=True)
        result["transport"] = "lockfile_fallback"
        return result
