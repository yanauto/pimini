from __future__ import annotations

import http.server
import json
import os
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from pimini.api import run_task
from pimini.core.contract import render_pi18_system_prompt
from pimini.grounding.resolver import ToolRegistrationError, build_registry_for_mode
from pimini.supervisor.daemon import DaemonConfig, TierMinus1Daemon
from pimini.supervisor.routines import (
    RoutineSpec,
    compute_routine_stats,
    detect_clarification_asks,
    record_routine_telemetry,
    render_routine_extra_instructions,
    render_routine_system_prompt,
    save_routine,
)
from pimini.timeutil import CST


def test_scoped_allowed_tools_and_defaults_injection_on_wire(work_root: Path) -> None:
    ws = work_root / "ws"
    st = work_root / "state"
    ws.mkdir()
    (ws / "notes.md").write_text("Meeting: Friday 10:00 CST\n", encoding="utf-8")

    # Closed-world validation rejects unknown or empty allowed_tools.
    with pytest.raises(ToolRegistrationError):
        build_registry_for_mode("pi_1_8_exact", allowed_tools=[])
    with pytest.raises(ToolRegistrationError):
        build_registry_for_mode("pi_1_8_exact", allowed_tools=["read", "nonexistent_tool"])

    received: list[dict[str, Any]] = []
    step = {"n": 0}

    class MockLLM(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            received.append(req)
            idx = step["n"]
            step["n"] += 1
            if idx == 0:
                # Out-of-scope tool call (`bash`) must be rejected by closed-world resolver when scoped to [search, read].
                msg = {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_bad",
                            "type": "function",
                            "function": {"name": "bash", "arguments": json.dumps({"command": "ls"})},
                        }
                    ],
                }
                finish = "tool_calls"
            elif idx == 1:
                msg = {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_rd",
                            "type": "function",
                            "function": {"name": "read", "arguments": json.dumps({"path": "notes.md"})},
                        }
                    ],
                }
                finish = "tool_calls"
            else:
                msg = {
                    "role": "assistant",
                    "content": 'Synced silently: [cite: notes.md | "Meeting: Friday 10:00 CST"].',
                }
                finish = "stop"

            data = json.dumps(
                {
                    "id": f"m_{idx}",
                    "object": "chat.completion",
                    "model": "mock-small",
                    "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 20, "total_tokens": 140},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockLLM)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        extra = render_routine_extra_instructions(
            {"output_format": "markdown_bullets", "timezone": "Asia/Shanghai"},
            routine_id="morning_notes",
        )
        res = run_task(
            workspace_dir=ws,
            state_dir=st,
            prompt="Summarize notes.md.",
            llm_base_url=f"http://127.0.0.1:{port}",
            model="mock-small",
            sandbox_mode="none_isolated_dir",
            enable_memory=False,
            allowed_tools=["search", "read"],
            extra_instructions=extra,
        )

        # Default None preserves byte-exact frozen prompt and 5-tool schema.
        received_default: list[dict[str, Any]] = []
        step["n"] = 2
        res_default = run_task(
            workspace_dir=ws,
            state_dir=st / "def",
            prompt="Say hi.",
            llm_base_url=f"http://127.0.0.1:{port}",
            model="mock-small",
            sandbox_mode="none_isolated_dir",
            enable_memory=False,
        )
        received_default.append(received[-1])
    finally:
        srv.shutdown()

    assert res.error is None
    assert [t["function"]["name"] for t in received[0]["tools"]] == ["search", "read"]
    sys_msg = received[0]["messages"][0]["content"]
    assert "output_format: markdown_bullets" in sys_msg
    assert "timezone: Asia/Shanghai" in sys_msg
    assert any(b.get("code") == "H1_UNKNOWN_TOOL" and b.get("tool_name") == "bash" for b in res.blocked_by_resolver)

    assert res_default.error is None
    assert received_default[0]["messages"][0]["content"] == render_pi18_system_prompt(enable_memory=False)
    assert [t["function"]["name"] for t in received_default[0]["tools"]] == ["read", "bash", "edit", "write", "search"]


def test_daemon_executes_routine_with_micro_prompt_and_records_telemetry(work_root: Path) -> None:
    ws = work_root / "ws"
    inbox = ws / "inbox"
    st = work_root / "state"
    inbox.mkdir(parents=True)
    (inbox / "item1.md").write_text("Invoice #402: Paid $120\n", encoding="utf-8")

    spec = RoutineSpec(
        routine_id="daily_inbox_digest",
        micro_prompt="Read changed inbox files and output a 1-line summary.",
        allowed_tools=("search", "read"),
        defaults={"max_items": "5", "language": "en", "conflict_policy": "prefer_latest"},
        watch_paths=(str(inbox),),
        interval_s=0.0,
    )
    save_routine(st, spec)

    wire_reqs: list[dict[str, Any]] = []

    class SilentMockLLM(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            wire_reqs.append(json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0)))))
            data = json.dumps(
                {
                    "id": "r1",
                    "object": "chat.completion",
                    "model": "mock-small",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "Digest complete: 1 paid invoice ($120)."},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 90, "completion_tokens": 12, "total_tokens": 102},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), SilentMockLLM)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    class StubSupervisor:
        def ensure_running(self) -> tuple[str, str, float]:
            return f"http://127.0.0.1:{port}", "k-local", 0.01

        def touch(self) -> None:
            pass

        def maybe_reap_idle(self) -> bool:
            return False

        def status(self) -> dict[str, Any]:
            return {"running": True, "pid": None}

    try:
        daemon = TierMinus1Daemon(
            DaemonConfig(state_dir=st, workspace_dir=ws, sandbox_mode="none_isolated_dir"),
            supervisor=StubSupervisor(),
            ac_power_fn=lambda: True,
        )
        r1 = daemon.run_once()
        assert len(r1["executed"]) == 1
        assert r1["executed"][0]["event_id"] == "daily_inbox_digest"
        assert r1["executed"][0]["telemetry"]["silent"] is True
        assert r1["executed"][0]["telemetry"]["total_asks"] == 0

        # Second run with unchanged inbox skips LLM via SHA-256 pre-filter.
        r2 = daemon.run_once()
        assert len(r2["executed"]) == 0
        assert r2["status"]["skipped_no_change"] >= 1
    finally:
        srv.shutdown()

    assert len(wire_reqs) == 1
    assert [t["function"]["name"] for t in wire_reqs[0]["tools"]] == ["search", "read"]
    sys_prompt = wire_reqs[0]["messages"][0]["content"]
    assert sys_prompt == render_routine_system_prompt(spec)
    assert "<routine_defaults>" in sys_prompt
    assert "conflict_policy: prefer_latest" in sys_prompt
    assert len(sys_prompt) < 1000

    stats = compute_routine_stats(st, days=7)
    row = next(r for r in stats["routines"] if r["routine_id"] == "daily_inbox_digest")
    assert row["runs"] == 1
    assert row["silent_rate"] == 1.0
    assert row["asks_per_routine_per_day"] == 0.0
    assert row["needs_default_tuning"] is False


def test_asks_per_routine_per_day_flags_missing_defaults_vs_silent(work_root: Path) -> None:
    st = work_root / "state"
    st.mkdir()

    # Clarification detector ignores URLs with query strings and fenced code blocks.
    assert detect_clarification_asks("Done. See https://example.com/report?id=123&mode=full\n```\nx ? a : b\n```") == 0
    assert detect_clarification_asks("Which output folder should I archive this file to?") == 1
    assert detect_clarification_asks("请问是否需要覆盖昨天的日报？") == 1
    assert detect_clarification_asks("Please clarify the preferred naming format.") == 1

    ref_now = datetime(2026, 12, 7, 10, 0, 0, tzinfo=CST)

    # Silent routine: 6 runs across 3 days, 0 asks -> asks_per_routine_per_day == 0.0, needs_default_tuning == False.
    for day_str in ("2026-12-05T09:00:00+08:00", "2026-12-06T09:00:00+08:00", "2026-12-07T09:00:00+08:00"):
        for _ in range(2):
            record_routine_telemetry(st, "quiet_notes_sync", {"final_text": "Synced 4 notes cleanly."}, ts_cst=day_str)

    # Noisy routine missing defaults: 3 asks across 2 observed days (Dec 6-7) -> 1.5 asks/day > 0.5 -> flagged!
    record_routine_telemetry(
        st,
        "noisy_triage",
        {"final_text": "Should I archive old receipts to archive/2026 or keep them?"},
        ts_cst="2026-12-06T11:00:00+08:00",
    )
    record_routine_telemetry(
        st,
        "noisy_triage",
        {"final_text": "Please confirm target folder.", "pending_approvals": [{"approval_id": "apr_1"}]},
        ts_cst="2026-12-07T08:30:00+08:00",
    )
    # Out-of-window record (>7 days old) must be excluded.
    record_routine_telemetry(
        st,
        "ancient_job",
        {"final_text": "Should I do X?"},
        ts_cst="2026-11-20T08:00:00+08:00",
    )

    stats = compute_routine_stats(st, days=7, ask_threshold=0.5, now=ref_now)
    by_id = {r["routine_id"]: r for r in stats["routines"]}
    assert "ancient_job" not in by_id

    quiet = by_id["quiet_notes_sync"]
    assert quiet["runs"] == 6
    assert quiet["silent_runs"] == 6
    assert quiet["silent_rate"] == 1.0
    assert quiet["asks_per_routine_per_day"] == 0.0
    assert quiet["needs_default_tuning"] is False
    assert quiet["missing_default_hint"] is False

    noisy = by_id["noisy_triage"]
    assert noisy["runs"] == 2
    assert noisy["silent_runs"] == 0
    assert noisy["approval_asks"] == 1
    assert noisy["clarification_asks"] == 2
    assert noisy["total_asks"] == 3
    assert noisy["observed_days"] == 2
    assert noisy["asks_per_routine_per_day"] == 1.5
    assert noisy["needs_default_tuning"] is True
    assert noisy["missing_default_hint"] is True
    assert "pimini routines add noisy_triage --default" in noisy["tuning_hint"]


def test_cli_routines_add_list_stats_and_remove(work_root: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    st = work_root / "cli_state"
    ws = work_root / "cli_ws"
    ws.mkdir()
    env = dict(os.environ, PYTHONPATH=str(repo_root))

    def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "pimini.cli", "--state-dir", str(st), *args],
            env=env,
            capture_output=True,
            text=True,
        )

    # 1. Add scoped routine with defaults & watch path.
    r_add = run_cli(
        "routines",
        "add",
        "inbox_watcher",
        "--prompt",
        "Summarize new notes silently.",
        "--tools",
        "search,read",
        "--default",
        "report_path=reports/inbox.md",
        "--default",
        "max_items=10",
        "--watch",
        str(ws),
        "--interval",
        "1800",
        "--json",
    )
    assert r_add.returncode == 0, r_add.stderr
    added = json.loads(r_add.stdout)
    assert added["routine"]["allowed_tools"] == ["search", "read"]
    assert added["routine"]["defaults"] == {"report_path": "reports/inbox.md", "max_items": "10"}

    # 2. List routines.
    r_list = run_cli("routines", "list", "--json")
    assert r_list.returncode == 0
    items = json.loads(r_list.stdout)
    assert len(items) == 1
    assert items[0]["routine_id"] == "inbox_watcher"

    # 3. Run daemon with fake executor producing 2 asks -> stats flags [TUNE DEFAULTS].
    daemon = TierMinus1Daemon(
        DaemonConfig(state_dir=st, workspace_dir=ws),
        task_executor=lambda ev: {"final_text": "Which summary format should I use?"},
        ac_power_fn=lambda: True,
    )
    (ws / "note.md").write_text("hello\n", encoding="utf-8")
    res_tick = daemon.run_once()
    assert len(res_tick["executed"]) == 1
    assert res_tick["executed"][0]["telemetry"]["clarification_asks"] == 1

    r_stats_json = run_cli("routines", "stats", "--days", "7", "--json")
    assert r_stats_json.returncode == 0
    st_data = json.loads(r_stats_json.stdout)
    row = next(r for r in st_data["routines"] if r["routine_id"] == "inbox_watcher")
    assert row["runs"] == 1
    assert row["asks_per_routine_per_day"] == 1.0
    assert row["needs_default_tuning"] is True

    r_stats_txt = run_cli("routines", "stats", "--days", "7")
    assert r_stats_txt.returncode == 0
    assert "[TUNE DEFAULTS]" in r_stats_txt.stdout
    assert "inbox_watcher" in r_stats_txt.stdout

    # 4. Update existing routine in-place with an extra --default (no --prompt needed on update).
    r_upd = run_cli("routines", "add", "inbox_watcher", "--default", "format=bullets", "--json")
    assert r_upd.returncode == 0, r_upd.stderr
    upd = json.loads(r_upd.stdout)["routine"]
    assert upd["defaults"]["format"] == "bullets"
    assert upd["defaults"]["max_items"] == "10"

    # 5. Remove routine cleanly.
    r_rm = run_cli("routines", "remove", "inbox_watcher", "--json")
    assert r_rm.returncode == 0
    assert json.loads(r_rm.stdout)["removed"] is True
    assert json.loads(run_cli("routines", "list", "--json").stdout) == []
