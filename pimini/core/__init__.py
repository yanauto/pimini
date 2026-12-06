from pimini.core.contract import CONTRACT_PATH, load_pi18_contract, pi18_tool_specs, render_pi18_system_prompt
from pimini.core.durable import CheckpointRecord, DurableStore
from pimini.core.killswitch import KillSwitch, ProcessEntry
from pimini.core.protocol import CompletionResponse, LlamaClient, SessionLogger, ToolCall
from pimini.core.search import SearchResult, search_workspace


def __getattr__(name: str):
    if name in {"AgentLoop", "DEFAULT_SYSTEM_PROMPT", "TaskResult", "estimate_tokens", "run_agent_loop"}:
        from pimini.core import loop

        return getattr(loop, name)
    raise AttributeError(f"module 'pimini.core' has no attribute {name!r}")


__all__ = [
    "AgentLoop",
    "CONTRACT_PATH",
    "CheckpointRecord",
    "CompletionResponse",
    "DEFAULT_SYSTEM_PROMPT",
    "DurableStore",
    "KillSwitch",
    "LlamaClient",
    "ProcessEntry",
    "SearchResult",
    "SessionLogger",
    "TaskResult",
    "ToolCall",
    "estimate_tokens",
    "load_pi18_contract",
    "pi18_tool_specs",
    "render_pi18_system_prompt",
    "run_agent_loop",
    "search_workspace",
]
