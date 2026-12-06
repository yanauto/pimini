from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from pimini.supervisor.daemon import DaemonConfig, FileChangeFilter, TierMinus1Daemon
from pimini.supervisor.llama_mgr import LlamaServerConfig, LlamaSupervisor, measure_process_rss_mb


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def test_llama_supervisor_rejects_no_go_flags_and_reaps_pgid_cleanly(work_root: Path) -> None:
    with pytest.raises(ValueError, match="NO_GO"):
        LlamaServerConfig(model_path="m.gguf", extra_args=("--sleep-idle-seconds", "30"))
    with pytest.raises(ValueError, match="loopback"):
        LlamaServerConfig(model_path="m.gguf", host="0.0.0.0")

    # Create a tiny executable fake llama-server serving /health and spawning a child to verify pgid reap.
    fake_bin = work_root / "fake-llama-server.py"
    fake_bin.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys, time\n"
        "from http.server import BaseHTTPRequestHandler, HTTPServer\n"
        "port = int(sys.argv[sys.argv.index('--port') + 1])\n"
        "class H(BaseHTTPRequestHandler):\n"
        "    def log_message(self, *a): pass\n"
        "    def do_GET(self):\n"
        "        body = json.dumps({'status': 'ok'}).encode()\n"
        "        self.send_response(200)\n"
        "        self.send_header('Content-Type', 'application/json')\n"
        "        self.send_header('Content-Length', str(len(body)))\n"
        "        self.end_headers()\n"
        "        self.wfile.write(body)\n"
        "    def do_POST(self):\n"
        "        self.do_GET()\n"
        "HTTPServer(('127.0.0.1', port), H).serve_forever()\n",
        encoding="utf-8",
    )
    os.chmod(fake_bin, 0o755)
    dummy_model = work_root / "dummy.gguf"
    dummy_model.write_bytes(b"GGUF")

    port = _free_port()
    cfg = LlamaServerConfig(
        model_path=str(dummy_model),
        binary=str(fake_bin),
        port=port,
        idle_ttl_s=0.4,
        slot_save_path=str(work_root / "slots"),
        startup_timeout_s=10.0,
        term_grace_s=2.0,
    )
    sup = LlamaSupervisor(cfg, state_dir=work_root / "state")
    try:
        base_url, api_key, cold_s = sup.ensure_running()
        assert base_url == f"http://127.0.0.1:{port}"
        assert len(api_key) >= 16
        assert cold_s >= 0.0
        st = sup.status()
        assert st["running"] is True
        pid = st["pid"]
        assert pid is not None and _pid_alive(pid)

        # Wait past idle TTL -> automatic reap guarantees zero lingering PIDs and key cleanup.
        time.sleep(0.5)
        assert sup.maybe_reap_idle() is True
        assert sup.is_running() is False
        assert not _pid_alive(pid)
        assert not (work_root / "state" / ".llama_api_key").exists()
    finally:
        sup.stop()


def test_daemon_zero_llm_prefilter_battery_guard_and_live_rss_under_25mb(work_root: Path) -> None:
    ws = work_root / "ws"
    st = work_root / "state"
    ws.mkdir()
    st.mkdir()
    watched = ws / "inbox.txt"
    watched.write_text("initial\n", encoding="utf-8")

    calls: list[dict] = []
    on_ac = [False]

    daemon = TierMinus1Daemon(
        DaemonConfig(state_dir=st, workspace_dir=ws, poll_interval_s=0.1, require_ac_for_periodic=True),
        task_executor=lambda ev: (calls.append(ev) or {"ok": True}),
        ac_power_fn=lambda: on_ac[0],
    )

    # Periodic non-urgent job defers on battery power.
    (daemon.events_dir / "01_periodic.json").write_text(
        json.dumps({"id": "p1", "kind": "periodic", "interval_s": 0.0, "urgent": False, "watch_paths": [str(ws)], "prompt": "sync"}),
        encoding="utf-8",
    )
    r1 = daemon.run_once()
    assert len(calls) == 0
    assert r1["status"]["deferred_battery"] == 1

    # Switch to AC power -> first scan sees new file, runs once.
    on_ac[0] = True
    r2 = daemon.run_once()
    assert len(calls) == 1

    # Second run with unchanged file -> 0-LLM SHA-256 pre-filter skips execution!
    r3 = daemon.run_once()
    assert len(calls) == 1
    assert r3["status"]["skipped_no_change"] >= 1

    # Modify file -> pre-filter detects real change and fires!
    watched.write_text("updated\n", encoding="utf-8")
    r4 = daemon.run_once()
    assert len(calls) == 2

    # Measure REAL live idle RSS of `python3 -m pimini daemon` subprocess (< 25 MB hard target).
    repo_root = Path(__file__).resolve().parent.parent
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root)
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "pimini",
            "--state-dir",
            str(st / "live_daemon"),
            "daemon",
            "--workspace",
            str(ws),
            "--poll-interval",
            "0.2",
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        status_file = st / "live_daemon" / "daemon_status.json"
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not status_file.exists():
            time.sleep(0.05)
        assert status_file.exists(), "live daemon did not write daemon_status.json"
        time.sleep(0.3)
        rss_mb = measure_process_rss_mb(proc.pid)
        assert rss_mb is not None and rss_mb < 25.0, f"Tier -1 daemon idle RSS too high: {rss_mb} MB (limit < 25 MB)"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()
