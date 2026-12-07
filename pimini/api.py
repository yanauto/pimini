from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from pimini.core.loop import TaskResult, run_agent_loop


def run_task(
    workspace_dir: Path | str,
    state_dir: Path | str,
    prompt: str,
    llm_base_url: str,
    model: str,
    api_key: str = "",
    sandbox_mode: str = "seatbelt",
    approval_mode: str = "queue",
    max_turns: int = 12,
    max_wall_clock_s: float = 120.0,
    enable_grounding: bool = True,
    enable_memory: bool = True,
    history: list[dict[str, Any]] | None = None,
    system_prompt_override: str | None = None,
    watchdog: Any = None,
    extra_headers: dict[str, str] | None = None,
    max_tokens: int = 2048,
    protocol_mode: str = "pi_1_8_exact",
    temperature: float = 0.0,
    seed: int | None = None,
    extra_body: dict[str, Any] | None = None,
    enable_citation_repair: bool = True,
    allowed_tools: Sequence[str] | None = None,
    extra_instructions: str | None = None,
) -> TaskResult:
    """Public PiMini v0.2 task contract shared by CLI, daemon, Headless Gym, and Stage 3 rollouts."""
    return run_agent_loop(
        workspace_dir=Path(workspace_dir),
        state_dir=Path(state_dir),
        prompt=prompt,
        llm_base_url=llm_base_url,
        model=model,
        api_key=api_key,
        sandbox_mode=sandbox_mode,
        approval_mode=approval_mode,
        max_turns=max_turns,
        max_wall_clock_s=max_wall_clock_s,
        enable_grounding=enable_grounding,
        enable_memory=enable_memory,
        history=history,
        system_prompt_override=system_prompt_override,
        watchdog=watchdog,
        extra_headers=extra_headers,
        max_tokens=max_tokens,
        protocol_mode=protocol_mode,
        temperature=temperature,
        seed=seed,
        extra_body=extra_body,
        enable_citation_repair=enable_citation_repair,
        allowed_tools=allowed_tools,
        extra_instructions=extra_instructions,
    )


__all__ = ["TaskResult", "run_task"]
