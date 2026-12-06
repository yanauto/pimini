from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from pimini.core.durable import DurableStore
from pimini.core.protocol import LlamaClient, SessionLogger, ToolCall


def test_llama_client_non_stream_stream_and_endpoints(make_mock_server) -> None:
    def handler(body: dict, idx: int) -> dict:
        if idx == 0:
            return {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "read", "arguments": '{"path": "a.txt"}'},
                                }
                            ],
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 120,
                    "completion_tokens": 18,
                    "prompt_tokens_details": {"cached_tokens": 40},
                },
                "timings": {"prompt_ms": 15.0, "predicted_per_second": 64.2},
            }
        return {
            "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Streamed answer"}}],
            "usage": {"prompt_tokens": 140, "completion_tokens": 10},
            "timings": {"prompt_ms": 8.0, "predicted_per_second": 70.0},
        }

    srv = make_mock_server(handler)
    client = LlamaClient(base_url=srv.base_url, api_key="ephemeral-test-key")

    assert client.health()["status"] == "ok"
    assert client.slots()[0]["id"] == 0
    assert client.save_slot(0, "slot0.bin")["n_saved"] == 128
    assert client.restore_slot(0, "slot0.bin")["filename"] == "slot0.bin"
    assert len(client.lora_adapters()) == 1
    assert client.set_lora_adapters([{"id": 0, "scale": 0.5}])["ok"] is True
    assert client.systemone({"input": "test"})["label"] == "SUPPORTED"

    r1 = client.chat_completions(
        messages=[{"role": "user", "content": "hi"}],
        model="local",
        json_schema={"type": "object", "properties": {"ok": {"type": "boolean"}}},
        grammar='root ::= "ok"',
    )
    assert len(r1.tool_calls) == 1
    assert r1.tool_calls[0].name == "read"
    assert r1.tool_calls[0].arguments == {"path": "a.txt"}
    assert r1.cache_read_tokens == 40
    assert srv.requests[0]["response_format"]["type"] == "json_schema"
    assert srv.requests[0]["grammar"] == 'root ::= "ok"'

    r2 = client.chat_completions(messages=[{"role": "user", "content": "hi"}], model="local", stream=True)
    assert r2.content == "Streamed answer"
    assert r2.ttft_s is not None and r2.ttft_s >= 0.0
    assert r2.completion_tokens == 10


def test_session_logger_pi_speed_compatibility(work_root: Path) -> None:
    log_path = work_root / "session.jsonl"
    logger = SessionLogger(log_path)
    logger.log_user("Read bills.md")
    logger.log_assistant(
        text="",
        tool_calls=[ToolCall(id="c1", name="read", arguments={"path": "bills.md"}, raw_arguments='{"path":"bills.md"}')],
        usage_input=500,
        usage_cache_read=200,
        usage_output=25,
        duration_ms=500.0,
        stop_reason="tool_calls",
    )
    logger.log_assistant(
        text="Done.",
        usage_input=600,
        usage_cache_read=450,
        usage_output=40,
        duration_ms=400.0,
        stop_reason="stop",
    )

    # Parse using pi-speed.py's exact field expectations.
    turns = []
    for raw in log_path.read_text(encoding="utf-8").splitlines():
        obj = json.loads(raw)
        msg = obj.get("message") if obj.get("type") == "message" else obj
        if msg.get("role") == "assistant":
            u = msg["usage"]
            ctx = u["input"] + u["cacheRead"]
            target = msg.get("stopReason", "")
            for c in msg.get("content", []):
                if c.get("type") == "toolCall":
                    target = c["arguments"].get("path") or c["name"]
                    break
            turns.append((ctx, u["input"], u["cacheRead"], u["output"], msg["durationMs"], target))

    assert turns == [
        (500, 300, 200, 25, 500, "bills.md"),
        (600, 150, 450, 40, 400, "stop"),
    ]


def test_durable_wal_survives_sigkill_and_enforces_idempotency(work_root: Path) -> None:
    db_path = work_root / "durable.db"
    repo_root = Path(__file__).resolve().parent.parent
    script = (
        f"import sys, time; sys.path.insert(0, {str(repo_root)!r}); "
        "from pimini.core.durable import DurableStore; "
        f"ds = DurableStore({str(db_path)!r}); "
        "ds.save_checkpoint('t_crash', 1, 'running', {'phase': 'read'}); "
        "k = ds.make_idempotency_key('t_crash', 'stage', {'path': 'a.md'}); "
        "ds.record_idempotent_result(k, 't_crash', 'stage', {'staged': True}); "
        "ds.save_checkpoint('t_crash', 2, 'running', {'phase': 'staged'}); "
        "print('COMMITTED', flush=True); "
        "time.sleep(60)"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", script],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        line = proc.stdout.readline().strip()
        assert line == "COMMITTED"
        os.kill(proc.pid, signal.SIGKILL)
        proc.wait(timeout=5.0)
    finally:
        if proc.poll() is None:
            proc.kill()

    recovered = DurableStore(db_path)
    latest = recovered.latest_checkpoint("t_crash")
    assert latest is not None
    assert latest.step == 2
    assert latest.payload == {"phase": "staged"}
    assert len(recovered.list_checkpoints("t_crash")) == 2

    k = recovered.make_idempotency_key("t_crash", "stage", {"path": "a.md"})
    assert recovered.get_idempotent_result(k) == {"staged": True}
    assert recovered.record_idempotent_result(k, "t_crash", "stage", {"staged": False}) is False
    assert recovered.get_idempotent_result(k) == {"staged": True}
