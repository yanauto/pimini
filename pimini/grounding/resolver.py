from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Sequence

from pimini.core.protocol import ToolCall

BUILTIN_TOOLS = frozenset({"read", "edit", "write", "bash", "search", "memory_search", "memory_propose"})
MCP_CANONICAL_RE = re.compile(r"^mcp__([a-z0-9][a-z0-9_-]*)__([a-z0-9][a-z0-9_-]*)$")

_SPOOF_PATTERNS = (
    re.compile(r"<tool_call>\s*\{.*?\}\s*</tool_call>", re.DOTALL),
    re.compile(r"```(?:json)?\s*\{\s*\"(?:name|tool)\"\s*:\s*\"[a-zA-Z0-9_-]+\"\s*,\s*\"(?:arguments|args|input)\"\s*:", re.DOTALL),
)


class ToolRegistrationError(ValueError):
    pass


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    source: str = "builtin"

    def to_openai_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass(frozen=True)
class ResolutionResult:
    ok: bool
    code: str
    reason: str
    tool_name: str
    normalized_args: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "code": self.code,
            "reason": self.reason,
            "tool_name": self.tool_name,
            "normalized_args": self.normalized_args,
        }


def _check_json_type(value: Any, expected_type: str) -> bool:
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "array":
        return isinstance(value, list)
    if expected_type == "object":
        return isinstance(value, dict)
    if expected_type == "null":
        return value is None
    return False


class ToolRegistry:
    """Rank 2 Closed-World Tool Resolution Rung (arXiv:2609.19425) enforcing H1-H5 & M1-M5."""

    def __init__(self) -> None:
        self._specs: dict[str, ToolSpec] = {}
        self._mcp_raw_names: dict[str, str] = {}

    def register(self, spec: ToolSpec) -> None:
        name = spec.name
        if spec.source == "builtin":
            if name not in BUILTIN_TOOLS:
                raise ToolRegistrationError(f"unknown builtin tool name: {name!r}")
        else:
            match = MCP_CANONICAL_RE.match(name)
            if not match:
                raise ToolRegistrationError(
                    f"MCP tool must use canonical mcp__<server>__<tool> double-underscore naming: {name!r}"
                )
            bare_tool = match.group(2)
            if bare_tool in BUILTIN_TOOLS:
                raise ToolRegistrationError(f"MCP tool {name!r} shadows builtin tool {bare_tool!r}")
            self._mcp_raw_names[name] = bare_tool

        if name in self._specs:
            raise ToolRegistrationError(f"duplicate tool registration rejected: {name!r}")
        self._specs[name] = spec

    def register_mcp_tool(
        self,
        server: str,
        tool: str,
        description: str,
        parameters: dict[str, Any],
    ) -> ToolSpec:
        srv = re.sub(r"[^a-z0-9_-]", "_", server.strip().lower()).strip("_")
        tl = re.sub(r"[^a-z0-9_-]", "_", tool.strip().lower()).strip("_")
        canonical = f"mcp__{srv}__{tl}"
        spec = ToolSpec(name=canonical, description=description, parameters=parameters, source=f"mcp:{srv}")
        self.register(spec)
        return spec

    def names(self) -> tuple[str, ...]:
        return tuple(self._specs.keys())

    def openai_tools(self) -> list[dict[str, Any]]:
        return [spec.to_openai_tool() for spec in self._specs.values()]

    def resolve(self, call: ToolCall) -> ResolutionResult:
        name = (call.name or "").strip()
        if name not in self._specs:
            # Flag single-underscore mcp_ hallucination or bare MCP name collision explicitly.
            if name.startswith("mcp_") and not name.startswith("mcp__"):
                return ResolutionResult(
                    False,
                    "M1_INVALID_MCP_NAMESPACE",
                    f"malformed MCP prefix (expected mcp__<server>__<tool>): {name!r}",
                    name,
                )
            return ResolutionResult(False, "H1_UNKNOWN_TOOL", f"tool not in closed registry: {name!r}", name)

        if call.parse_error is not None or call.arguments is None or not isinstance(call.arguments, dict):
            return ResolutionResult(
                False,
                "H2_MALFORMED_ARGUMENTS",
                call.parse_error or "tool arguments must be a JSON object",
                name,
            )

        spec = self._specs[name]
        schema = spec.parameters or {}
        props = schema.get("properties") or {}
        required = schema.get("required") or []
        args = call.arguments

        for key in required:
            if key not in args or args[key] is None:
                return ResolutionResult(
                    False,
                    "H3_MISSING_REQUIRED_KEY",
                    f"missing required argument {key!r} for tool {name!r}",
                    name,
                )

        # Closed-world schema check: reject undeclared arguments (H4).
        if schema.get("additionalProperties", False) is False:
            extra = [k for k in args if k not in props]
            if extra:
                return ResolutionResult(
                    False,
                    "H4_UNDECLARED_KEY",
                    f"undeclared argument(s) {extra} for tool {name!r}",
                    name,
                )

        normalized: dict[str, Any] = {}
        for key, val in args.items():
            if key not in props:
                normalized[key] = val
                continue
            prop_schema = props[key]
            expected_type = prop_schema.get("type")
            if expected_type is not None:
                types = expected_type if isinstance(expected_type, list) else [expected_type]
                if not any(_check_json_type(val, t) for t in types):
                    return ResolutionResult(
                        False,
                        "H5_TYPE_MISMATCH",
                        f"argument {key!r} expects {expected_type}, got {type(val).__name__}",
                        name,
                    )
            enum_vals = prop_schema.get("enum")
            if enum_vals is not None and val not in enum_vals:
                return ResolutionResult(
                    False,
                    "H5_ENUM_MISMATCH",
                    f"argument {key!r} value {val!r} not in allowed enum {enum_vals}",
                    name,
                )
            # Validate nested array-of-object items (e.g. pi 1.8.0 edit.edits[].{oldText, newText}).
            if expected_type == "array" and isinstance(val, list) and isinstance(prop_schema.get("items"), dict):
                item_schema = prop_schema["items"]
                item_type = item_schema.get("type")
                item_props = item_schema.get("properties") or {}
                item_req = item_schema.get("required") or []
                for idx_i, elem in enumerate(val):
                    if item_type and not _check_json_type(elem, item_type):
                        return ResolutionResult(
                            False,
                            "H5_TYPE_MISMATCH",
                            f"argument {key}[{idx_i}] expects {item_type}, got {type(elem).__name__}",
                            name,
                        )
                    if isinstance(elem, dict):
                        for rk in item_req:
                            if rk not in elem or elem[rk] is None:
                                return ResolutionResult(
                                    False,
                                    "H3_MISSING_REQUIRED_KEY",
                                    f"missing required key {rk!r} in {key}[{idx_i}]",
                                    name,
                                )
                        if item_schema.get("additionalProperties", False) is False:
                            extra_i = [k for k in elem if k not in item_props]
                            if extra_i:
                                return ResolutionResult(
                                    False,
                                    "H4_UNDECLARED_KEY",
                                    f"undeclared key(s) {extra_i} in {key}[{idx_i}]",
                                    name,
                                )
                        for ik, iv in elem.items():
                            if ik in item_props and item_props[ik].get("type"):
                                if not _check_json_type(iv, item_props[ik]["type"]):
                                    return ResolutionResult(
                                        False,
                                        "H5_TYPE_MISMATCH",
                                        f"key {key}[{idx_i}].{ik} expects {item_props[ik]['type']}, got {type(iv).__name__}",
                                        name,
                                    )
            normalized[key] = val

        return ResolutionResult(True, "OK", "resolved", name, normalized)


def detect_raw_json_tool_spoofing(text: str) -> list[str]:
    """Detect free-form prose attempting raw-JSON tool spoofing outside structured tool_calls."""
    if not text:
        return []
    hits: list[str] = []
    for pat in _SPOOF_PATTERNS:
        for m in pat.finditer(text):
            hits.append(m.group(0)[:160])
    # Also catch bare single-line JSON object with {"name": ..., "arguments": ...}
    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict) and ("name" in obj or "tool" in obj) and ("arguments" in obj or "args" in obj):
                hits.append(stripped[:160])
        except json.JSONDecodeError:
            pass
    return hits


def build_registry_for_mode(
    protocol_mode: str = "pi_1_8_exact",
    enable_memory: bool = True,
    allowed_tools: Sequence[str] | None = None,
) -> ToolRegistry:
    """Build closed-world registry for either Stage 3 canonical pi_1_8_exact or legacy_v012."""
    if allowed_tools is not None:
        wanted = list(dict.fromkeys(str(t).strip() for t in allowed_tools if str(t).strip()))
        if not wanted:
            raise ToolRegistrationError("allowed_tools must contain at least one tool")
        unknown = [t for t in wanted if t not in BUILTIN_TOOLS]
        if unknown:
            raise ToolRegistrationError(f"unknown builtin tool(s) in allowed_tools: {unknown}")
        full_reg = build_registry_for_mode(protocol_mode=protocol_mode, enable_memory=True, allowed_tools=None)
        scoped = ToolRegistry()
        for name in wanted:
            if name not in full_reg._specs:
                raise ToolRegistrationError(f"tool {name!r} unavailable in protocol_mode={protocol_mode!r}")
            scoped.register(full_reg._specs[name])
        return scoped

    if protocol_mode == "legacy_v012":
        return build_default_registry(enable_memory=enable_memory)
    if protocol_mode != "pi_1_8_exact":
        raise ValueError(f"unsupported protocol_mode: {protocol_mode!r}")

    from pimini.core.contract import pi18_tool_specs

    reg = ToolRegistry()
    for item in pi18_tool_specs(enable_memory=enable_memory):
        reg.register(
            ToolSpec(
                name=item["name"],
                description=item["description"],
                parameters=item["parameters"],
                source="builtin",
            )
        )
    return reg


def build_default_registry(enable_memory: bool = True) -> ToolRegistry:
    """Build PiMini's pi-compatible 4-tool (+ optional tiny memory) closed-world registry."""
    reg = ToolRegistry()
    reg.register(
        ToolSpec(
            name="read",
            description="Read a UTF-8 text file inside workspace.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path in workspace."},
                    "offset": {"type": "integer", "description": "1-based start line."},
                    "limit": {"type": "integer", "description": "Max lines to return."},
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        )
    )
    reg.register(
        ToolSpec(
            name="edit",
            description="Stage exact-match text replacement for a workspace file (requires approval to promote).",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path in workspace."},
                    "old_text": {"type": "string", "description": "Exact existing text to replace."},
                    "new_text": {"type": "string", "description": "Replacement text."},
                },
                "required": ["path", "old_text", "new_text"],
                "additionalProperties": False,
            },
        )
    )
    reg.register(
        ToolSpec(
            name="write",
            description="Stage full content write for a workspace file (requires approval to promote).",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path in workspace."},
                    "content": {"type": "string", "description": "File content to stage."},
                },
                "required": ["path", "content"],
                "additionalProperties": False,
            },
        )
    )
    reg.register(
        ToolSpec(
            name="bash",
            description="Run read-only shell command inside OS sandbox. Mutating/network/destructive ops halt for approval.",
            parameters={
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to run."},
                },
                "required": ["command"],
                "additionalProperties": False,
            },
        )
    )
    if enable_memory:
        reg.register(
            ToolSpec(
                name="memory_search",
                description="Search verified Tier-1 memory (read-only).",
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search query."},
                        "limit": {"type": "integer", "description": "Max items."},
                    },
                    "required": ["query"],
                    "additionalProperties": False,
                },
            )
        )
        reg.register(
            ToolSpec(
                name="memory_propose",
                description="Propose a factual memory entry backed by a workspace source quote.",
                parameters={
                    "type": "object",
                    "properties": {
                        "content": {"type": "string", "description": "Concise factual statement."},
                        "kind": {"type": "string", "enum": ["fact", "note", "preference", "rule", "skill"]},
                        "source_uri": {"type": "string", "description": "Relative workspace file path."},
                        "exact_quote": {"type": "string", "description": "Verbatim quote from source_uri."},
                    },
                    "required": ["content", "source_uri", "exact_quote"],
                    "additionalProperties": False,
                },
            )
        )
    return reg
