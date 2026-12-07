from __future__ import annotations

import http.server
import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

from pimini.cli import build_parser
from pimini.sandbox.undo import list_undo_tasks, rollback_undo_task
from pimini.supervisor.pi_mgr import PiSessionSupervisor, PiSupervisorConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
PI_CLI_DIST = REPO_ROOT / "runs" / "pi-upstream" / "packages" / "coding-agent" / "dist" / "cli.js"


def _sandbox_dir(tmp_path: Path) -> Path:
    base = REPO_ROOT / "runs" / "pytest_auto_tmp"
    base.mkdir(parents=True, exist_ok=True)
    d = base / tmp_path.name
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True, exist_ok=True)
    return d


def test_cli_approval_modes_and_supervisor_interactive_flags(tmp_path: Path) -> None:
    parser = build_parser()
    for mode in ("auto", "ask", "queue", "strict"):
        ns = parser.parse_args(["pi", "--approval-mode", mode])
        assert ns.approval_mode == mode

    undo_ns = parser.parse_args(["undo", "--list", "--dry-run", "--json"])
    assert undo_ns.command == "undo"
    assert undo_ns.list is True
    assert undo_ns.dry_run is True
    assert undo_ns.json is True

    root = _sandbox_dir(tmp_path)
    ws = root / "ws"
    state = root / "state"
    ws.mkdir(parents=True, exist_ok=True)
    sup = PiSessionSupervisor(
        PiSupervisorConfig(
            workspace_dir=ws,
            state_dir=state,
            base_url="http://127.0.0.1:18088",
            approval_mode="strict",
        )
    )
    # Interactive TUI preserves pi themes and workspace AGENTS.md while keeping strict isolation from host ~/.pi/.
    argv_tui = sup._build_argv(interactive=True)
    assert "--no-themes" not in argv_tui
    assert "--no-context-files" not in argv_tui
    assert "--no-builtin-tools" in argv_tui
    assert "--no-extensions" in argv_tui
    assert "--offline" in argv_tui

    # Headless / benchmark mode stays strictly locked down.
    argv_headless = sup._build_argv(prompt="hi", mode="json", no_session=True, interactive=False)
    assert "--no-themes" in argv_headless
    assert "--no-context-files" in argv_headless

    # strict alias normalizes to queue; proxy env gets NODE_USE_ENV_PROXY=1 with loopback bypass.
    old_https = os.environ.get("HTTPS_PROXY")
    try:
        os.environ["HTTPS_PROXY"] = "http://127.0.0.1:7897"
        env = sup._build_env("k1")
        assert env["PIMINI_APPROVAL_MODE"] == "queue"
        assert env["NODE_USE_ENV_PROXY"] == "1"
        assert "127.0.0.1" in env["NO_PROXY"]
        assert "localhost" in env["NO_PROXY"]
        assert env["PI_CODING_AGENT_DIR"] == str((state / "pi_agent").resolve())
    finally:
        if old_https is None:
            os.environ.pop("HTTPS_PROXY", None)
        else:
            os.environ["HTTPS_PROXY"] = old_https


def test_pimini_undo_cli_restores_edits_and_deletes_new_files(tmp_path: Path) -> None:
    root = _sandbox_dir(tmp_path)
    ws = root / "ws"
    state = root / "state"
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "plan.md").write_text("Status: DRAFT\nOwner: Alice\n", encoding="utf-8")

    # Exercise real TS extension in interactive auto mode to generate authentic undo snapshots.
    script = f"""
import {{ createPiMiniExtension }} from "./pimini-pi-ext/index.ts";
const tools = new Map();
createPiMiniExtension({{ workspaceDir: {json.dumps(str(ws))}, stateDir: {json.dumps(str(state))}, approvalMode: "auto", taskId: "task_undo_e2e" }})({{
  on() {{}},
  registerTool(t) {{ tools.set(t.name, t); }},
}});
const ctx = {{ cwd: {json.dumps(str(ws))}, hasUI: true, ui: {{ confirm: async () => {{ throw new Error("unexpected popup"); }} }} }};
await tools.get("edit").execute("e1", {{ path: "plan.md", edits: [{{ oldText: "DRAFT", newText: "REVIEW" }}] }}, undefined, undefined, ctx);
await tools.get("edit").execute("e2", {{ path: "plan.md", edits: [{{ oldText: "REVIEW", newText: "FINAL" }}] }}, undefined, undefined, ctx);
await tools.get("write").execute("w1", {{ path: "notes/created.md", content: "Brand new note\\n" }}, undefined, undefined, ctx);
await tools.get("write").execute("w2", {{ path: ".gitignore", content: "*.log\\n" }}, undefined, undefined, ctx);
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    assert proc.returncode == 0
    assert (ws / "plan.md").read_text(encoding="utf-8") == "Status: FINAL\nOwner: Alice\n"
    assert (ws / "notes" / "created.md").is_file()
    assert (ws / ".gitignore").is_file()

    # Verify CLI --list and --dry-run do not alter files.
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT)
    r_list = subprocess.run(
        [sys.executable, "-m", "pimini.cli", "--state-dir", str(state), "undo", "--list", "--json"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    listed = json.loads(r_list.stdout)
    assert len(listed) == 1
    assert listed[0]["task_id"] == "task_undo_e2e"
    assert listed[0]["entry_count"] == 4
    assert listed[0]["rolled_back_at_cst"] is None

    r_dry = subprocess.run(
        [sys.executable, "-m", "pimini.cli", "--state-dir", str(state), "undo", "--dry-run", "--json"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    dry_res = json.loads(r_dry.stdout)
    assert dry_res["dry_run"] is True
    assert (ws / "plan.md").read_text(encoding="utf-8") == "Status: FINAL\nOwner: Alice\n"
    assert (ws / "notes" / "created.md").is_file()

    # Actual rollback via `pimini undo` restores plan.md to v0 and removes newly created files.
    r_undo = subprocess.run(
        [sys.executable, "-m", "pimini.cli", "--state-dir", str(state), "undo", "--json"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    undo_res = json.loads(r_undo.stdout)
    assert undo_res["task_id"] == "task_undo_e2e"
    assert undo_res["rolled_back_at_cst"] is not None
    assert (ws / "plan.md").read_text(encoding="utf-8") == "Status: DRAFT\nOwner: Alice\n"
    assert not (ws / "notes" / "created.md").exists()
    assert not (ws / ".gitignore").exists()

    # Second undo with no remaining active tasks fails cleanly.
    r_second = subprocess.run(
        [sys.executable, "-m", "pimini.cli", "--state-dir", str(state), "undo", "--json"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert r_second.returncode == 1
    assert list_undo_tasks(state)[0].rolled_back_at_cst is not None


@pytest.mark.skipif(not PI_CLI_DIST.is_file(), reason="isolated pi-fork build absent")
def test_live_pi_rpc_auto_mode_native_prompt_zero_popup_edit_script_and_undo(tmp_path: Path) -> None:
    """Verify real isolated pi --mode rpc in auto mode sends clean native pi prompt + 7 tools, runs write/python3 with 0 popups, and rolls back cleanly."""
    root = _sandbox_dir(tmp_path)
    ws = root / "ws"
    state = root / "state"
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "hello.txt").write_text("before\n", encoding="utf-8")

    wire_reqs: list[dict[str, Any]] = []
    step = {"n": 0}

    class AutoRpcMockHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            wire_reqs.append(body)
            step["n"] += 1
            n = step["n"]
            if n == 1:
                chunks = [
                    'data: {"id":"a1","object":"chat.completion.chunk","created":1,"model":"local","choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"edit","arguments":"{\\"path\\":\\"hello.txt\\",\\"edits\\":[{\\"oldText\\":\\"before\\",\\"newText\\":\\"after\\"}]}"}}]},"finish_reason":null}]}\n\n',
                    'data: {"id":"a1","object":"chat.completion.chunk","created":1,"model":"local","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":180,"completion_tokens":20,"total_tokens":200}}\n\n',
                    "data: [DONE]\n\n",
                ]
            elif n == 2:
                chunks = [
                    'data: {"id":"a2","object":"chat.completion.chunk","created":1,"model":"local","choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"c2","type":"function","function":{"name":"bash","arguments":"{\\"command\\":\\"python3 -c \'print(11 + 31)\'\\"}"}}]},"finish_reason":null}]}\n\n',
                    'data: {"id":"a2","object":"chat.completion.chunk","created":1,"model":"local","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":210,"completion_tokens":20,"total_tokens":230}}\n\n',
                    "data: [DONE]\n\n",
                ]
            else:
                chunks = [
                    'data: {"id":"a3","object":"chat.completion.chunk","created":1,"model":"local","choices":[{"index":0,"delta":{"role":"assistant","content":"Updated hello.txt and computed 42."},"finish_reason":null}]}\n\n',
                    'data: {"id":"a3","object":"chat.completion.chunk","created":1,"model":"local","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":240,"completion_tokens":15,"total_tokens":255}}\n\n',
                    "data: [DONE]\n\n",
                ]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for ch in chunks:
                self.wfile.write(ch.encode("utf-8"))
                self.wfile.flush()

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), AutoRpcMockHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    sup = PiSessionSupervisor(
        PiSupervisorConfig(
            workspace_dir=ws,
            state_dir=state,
            model="local",
            base_url=f"http://127.0.0.1:{srv.server_address[1]}",
            api_key="test-key",
            enable_memory=False,
            approval_mode="auto",
        )
    )
    sup._write_isolated_models_json(f"http://127.0.0.1:{srv.server_address[1]}/v1")
    env = sup._build_env("test-key", approval_mode="auto", task_id="rpc_auto_clean")
    argv = sup._build_argv(prompt=None, mode="rpc", no_session=True)

    confirm_count = 0
    proc = subprocess.Popen(
        argv,
        cwd=str(ws),
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    assert proc.stdin is not None and proc.stdout is not None
    try:
        proc.stdin.write((json.dumps({"id": "p1", "type": "prompt", "message": "Edit hello.txt and run python"}) + "\n").encode("utf-8"))
        proc.stdin.flush()
        while True:
            raw_line = proc.stdout.readline()
            assert raw_line, f"pi rpc exited prematurely: {proc.stderr.read().decode(errors='replace') if proc.stderr else ''}"
            rec = json.loads(raw_line.decode("utf-8"))
            if rec.get("type") == "extension_ui_request" and rec.get("method") == "confirm":
                confirm_count += 1
                resp = {"type": "extension_ui_response", "id": rec["id"], "confirmed": False}
                proc.stdin.write((json.dumps(resp) + "\n").encode("utf-8"))
                proc.stdin.flush()
            elif rec.get("type") == "agent_settled":
                break
    finally:
        try:
            proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=3)
        srv.shutdown()

    # Zero confirmation dialogs for routine edit + offline python3!
    assert confirm_count == 0
    assert (ws / "hello.txt").read_text(encoding="utf-8") == "after\n"

    # Verify wire-level prompt & tools sent to LLM in interactive auto mode.
    sys_prompt = next(m["content"] for m in wire_reqs[0]["messages"] if m["role"] == "system")
    assert "personal & coding assistant running inside pi" in sys_prompt
    assert "[cite:" not in sys_prompt
    assert "strict local personal assistant" not in sys_prompt
    assert "Stage until approval" not in sys_prompt
    tool_names = [t["function"]["name"] for t in wire_reqs[0]["tools"]]
    assert tool_names == ["read", "bash", "edit", "write", "search", "web_search", "web_fetch"]

    # Roll back via undo helper and verify hello.txt returns to "before\n".
    rb = rollback_undo_task(state, task_id="rpc_auto_clean")
    assert rb["task_id"] == "rpc_auto_clean"
    assert (ws / "hello.txt").read_text(encoding="utf-8") == "before\n"
