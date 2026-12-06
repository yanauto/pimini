from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

CONTRACT_PATH = Path(__file__).resolve().parent / "pi18_contract.json"


@lru_cache(maxsize=1)
def load_pi18_contract() -> dict[str, Any]:
    return json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))


def render_pi18_system_prompt(
    *,
    enable_memory: bool = True,
    cwd_label: str | None = None,
) -> str:
    """Render the canonical pi 1.8.0-compatible system prompt shared by pimini-pi-ext and Headless Gym."""
    contract = load_pi18_contract()
    sec = contract["system_prompt_sections"]
    snippets: dict[str, str] = sec["tool_snippets"]

    tool_names = [t["name"] for t in contract["core_tools"]]
    if enable_memory:
        tool_names.extend(t["name"] for t in contract["memory_tools"])

    tools_body = "\n".join(f"- {name}: {snippets[name]}" for name in tool_names if name in snippets)
    rules_body = "\n".join(f"- {rule}" for rule in sec["rules"])
    cwd = (cwd_label or sec.get("cwd_label") or "/workspace").replace("\\", "/")

    return (
        f"{sec['preamble']}\n\n"
        f"<tools>\n{tools_body}\n</tools>\n\n"
        f"<rules>\n{rules_body}\n</rules>\n\n"
        f"<cwd>\n{cwd}\n</cwd>"
    )


def pi18_tool_specs(enable_memory: bool = True) -> list[dict[str, Any]]:
    contract = load_pi18_contract()
    specs = list(contract["core_tools"])
    if enable_memory:
        specs.extend(contract["memory_tools"])
    return specs
