from pimini.core.durable import CheckpointRecord, DurableStore
from pimini.core.killswitch import KillSwitch, ProcessEntry
from pimini.core.protocol import CompletionResponse, LlamaClient, SessionLogger, ToolCall


def __getattr__(name: str):
    if name in {"AgentLoop", "DEFAULT_SYSTEM_PROMPT", "TaskResult", "estimate_tokens", "run_agent_loop"}:
        from pimini.core import loop

        return getattr(loop, name)
    raise AttributeError(f"module 'pimini.core' has no attribute {name!r}")


__all__ = [
    "AgentLoop",
    "CheckpointRecord",
    "CompletionResponse",
    "DEFAULT_SYSTEM_PROMPT",
    "DurableStore",
    "KillSwitch",
    "LlamaClient",
    "ProcessEntry",
    "SessionLogger",
    "TaskResult",
    "ToolCall",
    "estimate_tokens",
    "run_agent_loop",
]
