from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pimini.timeutil import iso_cst, ts_ms

_INLINE_THINK_RE = re.compile(r"^\s*<think>([\s\S]*?)</think>\s*", re.DOTALL)
_INLINE_GEMMA_THOUGHT_RE = re.compile(r"^\s*<\|channel>thought\n([\s\S]*?)<channel\|>\s*", re.DOTALL)


def _split_inline_reasoning(content: str, existing_reasoning: str) -> tuple[str, str]:
    """Preserve explicit reasoning_content or split inline <think>/<|channel>thought blocks cleanly."""
    if existing_reasoning:
        return content, existing_reasoning
    if not content:
        return "", ""
    for rx in (_INLINE_THINK_RE, _INLINE_GEMMA_THOUGHT_RE):
        m = rx.match(content)
        if m:
            return content[m.end() :], m.group(1)
    return content, ""


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any] | None
    raw_arguments: str
    parse_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "arguments": self.arguments,
            "raw_arguments": self.raw_arguments,
            "parse_error": self.parse_error,
        }


@dataclass
class CompletionResponse:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str = "stop"
    reasoning_content: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_read_tokens: int = 0
    duration_ms: float = 0.0
    ttft_s: float | None = None
    timings: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)


def _build_opener(base_url: str) -> urllib.request.OpenerDirector:
    parsed = urllib.parse.urlparse(base_url)
    host = (parsed.hostname or "").lower()
    if host in {"127.0.0.1", "localhost", "::1"}:
        # Bypass host HTTP_PROXY so local llama-server traffic never detours through a proxy.
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener()


def _parse_tool_args(raw_args: Any) -> tuple[dict[str, Any] | None, str, str | None]:
    if isinstance(raw_args, dict):
        return raw_args, json.dumps(raw_args, ensure_ascii=False), None
    if not isinstance(raw_args, str):
        return None, str(raw_args), f"arguments must be JSON object or string, got {type(raw_args).__name__}"
    stripped = raw_args.strip()
    if not stripped:
        return {}, "{}", None
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError as exc:
        return None, raw_args, f"invalid JSON arguments: {exc}"
    if not isinstance(parsed, dict):
        return None, raw_args, f"tool arguments JSON must be object, got {type(parsed).__name__}"
    return parsed, raw_args, None


class LlamaClient:
    """Stdlib-only OpenAI/llama-server client with SSE telemetry and GBNF/JSON-schema support."""

    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        extra_headers: dict[str, str] | None = None,
        timeout_s: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.extra_headers = dict(extra_headers or {})
        self.timeout_s = float(timeout_s)
        self._opener = _build_opener(self.base_url)

    def _endpoint(self, path: str) -> str:
        # Handle callers passing either http://127.0.0.1:8080 or http://127.0.0.1:8080/v1.
        if self.base_url.endswith("/v1") and path.startswith("/v1/"):
            return self.base_url + path[3:]
        if self.base_url.endswith("/v1") and not path.startswith("/v1/"):
            return self.base_url[:-3] + path
        return self.base_url + path

    def _headers(self, json_body: bool = True) -> dict[str, str]:
        hdrs = {"Accept": "application/json"}
        if json_body:
            hdrs["Content-Type"] = "application/json"
        if self.api_key:
            hdrs["Authorization"] = f"Bearer {self.api_key}"
        hdrs.update(self.extra_headers)
        return hdrs

    def _request_json(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | list[Any] | None = None,
        timeout_s: float | None = None,
    ) -> Any:
        url = self._endpoint(path)
        data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
        req = urllib.request.Request(
            url,
            data=data,
            headers=self._headers(json_body=body is not None),
            method=method,
        )
        with self._opener.open(req, timeout=timeout_s or self.timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            if not raw.strip():
                return {}
            return json.loads(raw)

    def health(self, timeout_s: float = 5.0) -> dict[str, Any]:
        return self._request_json("GET", "/health", timeout_s=timeout_s)

    def slots(self, timeout_s: float = 10.0) -> list[dict[str, Any]]:
        out = self._request_json("GET", "/slots", timeout_s=timeout_s)
        return out if isinstance(out, list) else []

    def save_slot(self, slot_id: int, filename: str, timeout_s: float = 30.0) -> dict[str, Any]:
        return self._request_json(
            "POST",
            f"/slots/{int(slot_id)}?action=save",
            body={"filename": filename},
            timeout_s=timeout_s,
        )

    def restore_slot(self, slot_id: int, filename: str, timeout_s: float = 30.0) -> dict[str, Any]:
        return self._request_json(
            "POST",
            f"/slots/{int(slot_id)}?action=restore",
            body={"filename": filename},
            timeout_s=timeout_s,
        )

    def lora_adapters(self, timeout_s: float = 10.0) -> list[dict[str, Any]]:
        out = self._request_json("GET", "/lora-adapters", timeout_s=timeout_s)
        return out if isinstance(out, list) else []

    def set_lora_adapters(self, adapters: list[dict[str, Any]], timeout_s: float = 15.0) -> Any:
        return self._request_json("POST", "/lora-adapters", body=adapters, timeout_s=timeout_s)

    def systemone(self, payload: dict[str, Any], timeout_s: float = 30.0) -> dict[str, Any]:
        out = self._request_json("POST", "/v1/systemone", body=payload, timeout_s=timeout_s)
        return out if isinstance(out, dict) else {"raw": out}

    def chat_completions(
        self,
        messages: list[dict[str, Any]],
        model: str,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        stream: bool = False,
        json_schema: dict[str, Any] | None = None,
        grammar: str | None = None,
        extra_body: dict[str, Any] | None = None,
        timeout_s: float | None = None,
    ) -> CompletionResponse:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream,
        }
        if tools:
            payload["tools"] = tools
            if tool_choice is not None:
                payload["tool_choice"] = tool_choice
        if json_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "pimini_structured",
                    "strict": True,
                    "schema": json_schema,
                },
            }
        if grammar is not None:
            payload["grammar"] = grammar
        if stream:
            payload["stream_options"] = {"include_usage": True}
        if extra_body:
            payload.update(extra_body)

        t0 = time.monotonic()
        if stream:
            return self._chat_stream(payload, t0, timeout_s or self.timeout_s)
        raw = self._request_json("POST", "/v1/chat/completions", body=payload, timeout_s=timeout_s)
        dt = time.monotonic() - t0
        return self._parse_non_stream(raw, dt)

    def _parse_non_stream(self, raw: dict[str, Any], elapsed_s: float) -> CompletionResponse:
        choices = raw.get("choices") or []
        choice = choices[0] if choices else {}
        msg = choice.get("message") or {}
        raw_content = msg.get("content") or ""
        raw_reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
        content, reasoning_content = _split_inline_reasoning(raw_content, raw_reasoning)
        finish_reason = choice.get("finish_reason") or "stop"

        calls: list[ToolCall] = []
        for idx, tc in enumerate(msg.get("tool_calls") or []):
            fn = tc.get("function") or {}
            name = str(fn.get("name") or "")
            parsed, raw_args, err = _parse_tool_args(fn.get("arguments", "{}"))
            calls.append(
                ToolCall(
                    id=str(tc.get("id") or f"call_{idx}"),
                    name=name,
                    arguments=parsed,
                    raw_arguments=raw_args,
                    parse_error=err,
                )
            )

        usage = raw.get("usage") or {}
        prompt_details = usage.get("prompt_tokens_details") or {}
        timings = raw.get("timings") or {}
        cache_read = int(
            prompt_details.get("cached_tokens")
            or timings.get("cache_n")
            or 0
        )
        prompt_tokens = int(usage.get("prompt_tokens") or timings.get("prompt_n") or 0)
        completion_tokens = int(usage.get("completion_tokens") or timings.get("predicted_n") or 0)
        ttft_s: float | None = None
        if isinstance(timings.get("prompt_ms"), (int, float)):
            ttft_s = float(timings["prompt_ms"]) / 1000.0
        else:
            ttft_s = elapsed_s

        return CompletionResponse(
            content=content,
            tool_calls=calls,
            finish_reason=finish_reason,
            reasoning_content=reasoning_content,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cache_read_tokens=cache_read,
            duration_ms=elapsed_s * 1000.0,
            ttft_s=ttft_s,
            timings=timings if isinstance(timings, dict) else {},
            raw=raw,
        )

    def _chat_stream(self, payload: dict[str, Any], t0: float, timeout_s: float) -> CompletionResponse:
        url = self._endpoint("/v1/chat/completions")
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = self._headers(json_body=True)
        headers["Accept"] = "text/event-stream"
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")

        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tc_acc: dict[int, dict[str, str]] = {}
        finish_reason = "stop"
        usage: dict[str, Any] = {}
        timings: dict[str, Any] = {}
        ttft_s: float | None = None

        with self._opener.open(req, timeout=timeout_s) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                try:
                    chunk = json.loads(body)
                except json.JSONDecodeError:
                    continue
                if isinstance(chunk.get("usage"), dict):
                    usage = chunk["usage"]
                if isinstance(chunk.get("timings"), dict):
                    timings = chunk["timings"]
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                c0 = choices[0]
                if c0.get("finish_reason"):
                    finish_reason = str(c0["finish_reason"])
                delta = c0.get("delta") or {}
                if delta.get("reasoning_content") or delta.get("reasoning"):
                    if ttft_s is None:
                        ttft_s = time.monotonic() - t0
                    reasoning_parts.append(str(delta.get("reasoning_content") or delta.get("reasoning")))
                if delta.get("content"):
                    if ttft_s is None:
                        ttft_s = time.monotonic() - t0
                    content_parts.append(str(delta["content"]))
                for tc_delta in delta.get("tool_calls") or []:
                    if ttft_s is None:
                        ttft_s = time.monotonic() - t0
                    idx = int(tc_delta.get("index", 0))
                    slot = tc_acc.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                    if tc_delta.get("id"):
                        slot["id"] = str(tc_delta["id"])
                    fn = tc_delta.get("function") or {}
                    if fn.get("name"):
                        slot["name"] += str(fn["name"])
                    if fn.get("arguments"):
                        slot["arguments"] += str(fn["arguments"])

        elapsed_s = time.monotonic() - t0
        calls: list[ToolCall] = []
        for idx in sorted(tc_acc):
            slot = tc_acc[idx]
            parsed, raw_args, err = _parse_tool_args(slot["arguments"])
            calls.append(
                ToolCall(
                    id=slot["id"] or f"call_{idx}",
                    name=slot["name"],
                    arguments=parsed,
                    raw_arguments=raw_args,
                    parse_error=err,
                )
            )

        prompt_details = usage.get("prompt_tokens_details") or {}
        cache_read = int(prompt_details.get("cached_tokens") or timings.get("cache_n") or 0)
        prompt_tokens = int(usage.get("prompt_tokens") or timings.get("prompt_n") or 0)
        completion_tokens = int(usage.get("completion_tokens") or timings.get("predicted_n") or 0)

        content, reasoning_content = _split_inline_reasoning("".join(content_parts), "".join(reasoning_parts))
        return CompletionResponse(
            content=content,
            tool_calls=calls,
            finish_reason=finish_reason,
            reasoning_content=reasoning_content,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cache_read_tokens=cache_read,
            duration_ms=elapsed_s * 1000.0,
            ttft_s=ttft_s if ttft_s is not None else elapsed_s,
            timings=timings,
            raw={"streamed": True, "usage": usage, "timings": timings},
        )


class SessionLogger:
    """Append-only JSONL logger compatible with pi 1.8.0 and pi-speed.py."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _append(self, record: dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def log_user(self, text: str, timestamp_ms: int | None = None) -> None:
        self._append(
            {
                "type": "message",
                "ts_cst": iso_cst(),
                "message": {
                    "role": "user",
                    "timestamp": timestamp_ms if timestamp_ms is not None else ts_ms(),
                    "content": [{"type": "text", "text": text}],
                },
            }
        )

    def log_assistant(
        self,
        text: str,
        tool_calls: list[ToolCall] | None = None,
        usage_input: int = 0,
        usage_cache_read: int = 0,
        usage_output: int = 0,
        duration_ms: float = 0.0,
        stop_reason: str = "stop",
        error_message: str | None = None,
        timestamp_ms: int | None = None,
    ) -> None:
        content: list[dict[str, Any]] = []
        if text:
            content.append({"type": "text", "text": text})
        for tc in tool_calls or []:
            content.append(
                {
                    "type": "toolCall",
                    "id": tc.id,
                    "name": tc.name,
                    "arguments": tc.arguments if tc.arguments is not None else {},
                }
            )
        # Keep usage.input as non-cached new tokens when cache_read <= usage_input so pi-speed.py Ctx=inp+cache stays exact.
        new_inp = max(0, int(usage_input) - int(usage_cache_read)) if usage_cache_read <= usage_input else int(usage_input)
        msg: dict[str, Any] = {
            "role": "assistant",
            "timestamp": timestamp_ms if timestamp_ms is not None else ts_ms(),
            "durationMs": int(round(duration_ms)),
            "stopReason": stop_reason,
            "usage": {
                "input": new_inp,
                "cacheRead": int(usage_cache_read),
                "output": int(usage_output),
            },
            "content": content,
        }
        if error_message:
            msg["errorMessage"] = error_message
        self._append({"type": "message", "ts_cst": iso_cst(), "message": msg})

    def log_tool_result(
        self,
        tool_call_id: str,
        tool_name: str,
        output: str,
        is_error: bool = False,
        receipt_id: str | None = None,
    ) -> None:
        self._append(
            {
                "type": "tool_result",
                "ts_cst": iso_cst(),
                "toolCallId": tool_call_id,
                "toolName": tool_name,
                "isError": is_error,
                "receiptId": receipt_id,
                "output": output,
            }
        )

    def log_event(self, kind: str, data: dict[str, Any]) -> None:
        self._append({"type": kind, "ts_cst": iso_cst(), "data": data})
