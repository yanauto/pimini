from __future__ import annotations

import json
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from pimini.core.protocol import LlamaClient


@dataclass(frozen=True)
class WatchdogVerdict:
    verdict: str  # SUPPORTED | UNSUPPORTED | CONTRADICTED | UNCERTAIN
    score: float
    reason: str
    latency_ms: float
    backend: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "score": round(self.score, 4),
            "reason": self.reason,
            "latency_ms": round(self.latency_ms, 3),
            "backend": self.backend,
        }


class BaseWatchdog(ABC):
    """Rank 5 Pluggable Tier-0 semantic grounding watchdog interface."""

    @abstractmethod
    def check(self, claim: str, evidence: str) -> WatchdogVerdict:
        raise NotImplementedError


class NoopWatchdog(BaseWatchdog):
    def check(self, claim: str, evidence: str) -> WatchdogVerdict:
        return WatchdogVerdict(
            verdict="SUPPORTED",
            score=1.0,
            reason="noop watchdog",
            latency_ms=0.0,
            backend="noop",
        )


_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_WORD_RE = re.compile(r"[A-Za-z0-9_]{3,}|[\u4e00-\u9fff]{2,}")


class HeuristicWatchdog(BaseWatchdog):
    """Zero-GPU deterministic numeric & lexical overlap watchdog for CPU-only verification."""

    def check(self, claim: str, evidence: str) -> WatchdogVerdict:
        t0 = time.perf_counter()
        if not evidence.strip():
            return WatchdogVerdict(
                verdict="UNSUPPORTED",
                score=0.0,
                reason="empty Tier-0 evidence",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                backend="heuristic",
            )
        claim_nums = set(_NUM_RE.findall(claim))
        ev_nums = set(_NUM_RE.findall(evidence))
        missing_nums = claim_nums - ev_nums
        if missing_nums:
            return WatchdogVerdict(
                verdict="CONTRADICTED",
                score=0.1,
                reason=f"claim numbers not in evidence: {sorted(missing_nums)}",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                backend="heuristic",
            )
        c_toks = {t.lower() for t in _WORD_RE.findall(claim)}
        e_toks = {t.lower() for t in _WORD_RE.findall(evidence)}
        if not c_toks:
            return WatchdogVerdict(
                verdict="UNCERTAIN",
                score=0.5,
                reason="no substantive tokens in claim",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                backend="heuristic",
            )
        overlap = len(c_toks & e_toks) / len(c_toks)
        verdict = "SUPPORTED" if overlap >= 0.4 else "UNSUPPORTED"
        return WatchdogVerdict(
            verdict=verdict,
            score=overlap,
            reason=f"token overlap={overlap:.2f}",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            backend="heuristic",
        )


_WATCHDOG_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["SUPPORTED", "UNSUPPORTED", "CONTRADICTED", "UNCERTAIN"]},
        "score": {"type": "number"},
        "reason": {"type": "string"},
    },
    "required": ["verdict", "score", "reason"],
    "additionalProperties": False,
}


class LlamaServerWatchdog(BaseWatchdog):
    """Connects to Stage 2 bilingual watchdog served by llama-server (/v1/chat/completions or /v1/systemone)."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "",
        mode: str = "chat",
        timeout_s: float = 15.0,
    ) -> None:
        self.client = LlamaClient(base_url=base_url, api_key=api_key, timeout_s=timeout_s)
        self.model = model
        self.mode = mode  # "chat" or "systemone"

    def check(self, claim: str, evidence: str) -> WatchdogVerdict:
        t0 = time.perf_counter()
        try:
            if self.mode == "systemone":
                raw = self.client.systemone(
                    {
                        "model": self.model,
                        "input": f"EVIDENCE:\n{evidence}\n\nCLAIM:\n{claim}",
                        "labels": ["SUPPORTED", "UNSUPPORTED", "CONTRADICTED", "UNCERTAIN"],
                    }
                )
                label = str(raw.get("label") or raw.get("verdict") or "UNCERTAIN").upper()
                if label not in {"SUPPORTED", "UNSUPPORTED", "CONTRADICTED", "UNCERTAIN"}:
                    label = "UNCERTAIN"
                score = float(raw.get("score") or raw.get("confidence") or 0.5)
                return WatchdogVerdict(
                    verdict=label,
                    score=score,
                    reason=str(raw.get("reason") or "systemone classification"),
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    backend="llama_server_systemone",
                )

            resp = self.client.chat_completions(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a strict faithfulness verifier. Given EVIDENCE and CLAIM, "
                            "output JSON with verdict (SUPPORTED, UNSUPPORTED, CONTRADICTED, UNCERTAIN), score (0..1), reason."
                        ),
                    },
                    {"role": "user", "content": f"EVIDENCE:\n{evidence}\n\nCLAIM:\n{claim}"},
                ],
                temperature=0.0,
                max_tokens=160,
                json_schema=_WATCHDOG_SCHEMA,
            )
            parsed = json.loads(resp.content)
            label = str(parsed.get("verdict", "UNCERTAIN")).upper()
            if label not in {"SUPPORTED", "UNSUPPORTED", "CONTRADICTED", "UNCERTAIN"}:
                label = "UNCERTAIN"
            return WatchdogVerdict(
                verdict=label,
                score=float(parsed.get("score", 0.5)),
                reason=str(parsed.get("reason", "")),
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                backend="llama_server_chat",
            )
        except Exception as exc:
            return WatchdogVerdict(
                verdict="UNCERTAIN",
                score=0.0,
                reason=f"watchdog error: {exc}",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                backend=f"llama_server_{self.mode}",
            )
