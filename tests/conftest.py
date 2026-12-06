from __future__ import annotations

import json
import secrets
import shutil
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
TEST_TMP_BASE = REPO_ROOT / "runs" / "test_tmp"


@pytest.fixture()
def work_root() -> Path:
    TEST_TMP_BASE.mkdir(parents=True, exist_ok=True)
    # Keep directory name short so macOS AF_UNIX socket paths stay well under 104 bytes.
    d = TEST_TMP_BASE / f"t_{secrets.token_hex(4)}"
    d.mkdir(parents=True, exist_ok=True)
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


class MockOpenAIServer:
    def __init__(self, handler_fn: Callable[[dict[str, Any], int], dict[str, Any]]) -> None:
        self._handler_fn = handler_fn
        self.requests: list[dict[str, Any]] = []
        self.saved_slots: list[dict[str, Any]] = []
        self.lora_adapters: list[dict[str, Any]] = [{"id": 0, "path": "adapter.gguf", "scale": 1.0}]
        self._call_idx = 0
        self._lock = threading.Lock()
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send_json(self, code: int, payload: Any) -> None:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                if self.path == "/health":
                    self._send_json(200, {"status": "ok"})
                elif self.path == "/slots":
                    self._send_json(200, [{"id": 0, "state": 0}])
                elif self.path == "/lora-adapters":
                    self._send_json(200, parent.lora_adapters)
                else:
                    self._send_json(404, {"error": "not found"})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
                body = json.loads(raw) if raw.strip() else {}

                if self.path.startswith("/slots/"):
                    parent.saved_slots.append({"path": self.path, "body": body})
                    self._send_json(200, {"filename": body.get("filename", ""), "n_saved": 128})
                    return

                if self.path == "/lora-adapters":
                    parent.lora_adapters = body if isinstance(body, list) else []
                    self._send_json(200, {"ok": True})
                    return

                if self.path == "/v1/systemone":
                    self._send_json(200, {"label": "SUPPORTED", "score": 0.96, "reason": "mock systemone ok"})
                    return

                if self.path == "/v1/chat/completions":
                    with parent._lock:
                        idx = parent._call_idx
                        parent._call_idx += 1
                        parent.requests.append(body)
                    reply = parent._handler_fn(body, idx)
                    if body.get("stream"):
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.end_headers()
                        msg = (reply.get("choices") or [{}])[0].get("message") or {}
                        content = msg.get("content") or ""
                        if content:
                            chunk = {
                                "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}]
                            }
                            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                        if msg.get("tool_calls"):
                            tc_deltas = []
                            for i, tc in enumerate(msg["tool_calls"]):
                                tc_deltas.append(
                                    {
                                        "index": i,
                                        "id": tc.get("id", f"call_{i}"),
                                        "type": "function",
                                        "function": tc.get("function", {}),
                                    }
                                )
                            chunk = {
                                "choices": [{"index": 0, "delta": {"tool_calls": tc_deltas}, "finish_reason": None}]
                            }
                            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                        final_chunk = {
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {},
                                    "finish_reason": (reply.get("choices") or [{}])[0].get("finish_reason", "stop"),
                                }
                            ],
                            "usage": reply.get("usage", {"prompt_tokens": 100, "completion_tokens": 20}),
                            "timings": reply.get("timings", {"prompt_ms": 12.0, "predicted_per_second": 55.0}),
                        }
                        self.wfile.write(f"data: {json.dumps(final_chunk)}\n\n".encode("utf-8"))
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    else:
                        self._send_json(200, reply)
                    return

                self._send_json(404, {"error": "not found"})

        self._srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self._srv.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._srv.shutdown()
        self._srv.server_close()
        self._thread.join(timeout=2.0)


@pytest.fixture()
def make_mock_server():
    servers: list[MockOpenAIServer] = []

    def _factory(fn: Callable[[dict[str, Any], int], dict[str, Any]]) -> MockOpenAIServer:
        srv = MockOpenAIServer(fn)
        servers.append(srv)
        return srv

    yield _factory
    for s in servers:
        s.close()
