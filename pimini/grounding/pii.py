from __future__ import annotations

import re
from dataclasses import dataclass, field


class ZeroDiffViolation(RuntimeError):
    pass


@dataclass(frozen=True)
class PIISpan:
    start: int
    end: int
    label: str
    source: str = "regex"

    def to_dict(self) -> dict:
        return {"start": self.start, "end": self.end, "label": self.label, "source": self.source}


@dataclass(frozen=True)
class RedactionResult:
    redacted_text: str
    applied_spans: list[PIISpan] = field(default_factory=list)
    zero_diff_verified: bool = True


_PEM_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]+?-----END [A-Z0-9 ]*PRIVATE KEY-----"
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_AWS_KEY_RE = re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")
_HF_TOKEN_RE = re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")
_OPENAI_KEY_RE = re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}\b")
_GITHUB_TOKEN_RE = re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")
_CN_PHONE_RE = re.compile(r"(?<!\d)(?:\+?86[- ]?)?(1[3-9]\d{9})(?!\d)")
_US_PHONE_RE = re.compile(r"(?<!\d)(?:\+1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}(?!\d)")
_CN_ID_RE = re.compile(r"(?<!\d)([1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx])(?!\d)")
_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")

_CN_ID_WEIGHTS = (7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2)
_CN_ID_CHECKS = "10X98765432"


def luhn_valid(digits: str) -> bool:
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        d = ord(ch) - 48
        if idx % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def cn_resident_id_valid(code: str) -> bool:
    if len(code) != 18 or not code[:17].isdigit():
        return False
    weighted = sum((ord(code[i]) - 48) * _CN_ID_WEIGHTS[i] for i in range(17))
    return _CN_ID_CHECKS[weighted % 11] == code[17].upper()


def detect_pii_regex(text: str) -> list[PIISpan]:
    spans: list[PIISpan] = []
    for pat, label in (
        (_PEM_RE, "PEM_PRIVATE_KEY"),
        (_AWS_KEY_RE, "AWS_ACCESS_KEY"),
        (_HF_TOKEN_RE, "HF_TOKEN"),
        (_OPENAI_KEY_RE, "API_SECRET_KEY"),
        (_GITHUB_TOKEN_RE, "GITHUB_TOKEN"),
        (_EMAIL_RE, "EMAIL"),
        (_CN_PHONE_RE, "PHONE_CN"),
        (_US_PHONE_RE, "PHONE"),
    ):
        for m in pat.finditer(text):
            spans.append(PIISpan(m.start(), m.end(), label, "regex"))

    for m in _CN_ID_RE.finditer(text):
        if cn_resident_id_valid(m.group(1)):
            spans.append(PIISpan(m.start(1), m.end(1), "CN_ID", "checksum"))

    for m in _CARD_CANDIDATE_RE.finditer(text):
        raw = m.group(0).strip(" -")
        digits = re.sub(r"[ -]", "", raw)
        if luhn_valid(digits):
            start = m.start() + (m.group(0).find(raw))
            spans.append(PIISpan(start, start + len(raw), "CREDIT_CARD", "checksum"))

    return spans


def union_spans(*span_groups: list[PIISpan], text_len: int | None = None) -> list[PIISpan]:
    """Merge deterministic regex, optional NER, and LLM semantic offset spans into disjoint sorted intervals."""
    flat: list[PIISpan] = []
    for grp in span_groups:
        for sp in grp:
            s = max(0, int(sp.start))
            e = int(sp.end) if text_len is None else min(text_len, int(sp.end))
            if e > s:
                flat.append(PIISpan(s, e, sp.label, sp.source))
    if not flat:
        return []
    flat.sort(key=lambda sp: (sp.start, -(sp.end - sp.start)))
    merged: list[PIISpan] = [flat[0]]
    for sp in flat[1:]:
        prev = merged[-1]
        if sp.start < prev.end:
            new_end = max(prev.end, sp.end)
            label = prev.label if prev.label == sp.label else f"{prev.label}+{sp.label}"
            src = prev.source if prev.source == sp.source else f"{prev.source}+{sp.source}"
            merged[-1] = PIISpan(prev.start, new_end, label, src)
        else:
            merged.append(sp)
    return merged


def verify_zero_diff(
    original: str,
    redacted: str,
    applied_spans: list[PIISpan],
    placeholder_fmt: str = "[REDACTED:{label}]",
) -> bool:
    """Assert every byte outside applied_spans is bit-for-bit identical between original and redacted."""
    orig_pos = 0
    red_pos = 0
    for sp in applied_spans:
        orig_seg = original[orig_pos : sp.start]
        red_seg = redacted[red_pos : red_pos + len(orig_seg)]
        if orig_seg.encode("utf-8") != red_seg.encode("utf-8"):
            return False
        orig_pos = sp.end
        red_pos += len(orig_seg)
        placeholder = placeholder_fmt.format(label=sp.label)
        if redacted[red_pos : red_pos + len(placeholder)] != placeholder:
            return False
        red_pos += len(placeholder)
    tail_orig = original[orig_pos:]
    tail_red = redacted[red_pos:]
    return tail_orig.encode("utf-8") == tail_red.encode("utf-8")


def redact_pii(
    text: str,
    extra_spans: list[PIISpan] | None = None,
    placeholder_fmt: str = "[REDACTED:{label}]",
) -> RedactionResult:
    """Rank 4 deterministic span-offset union + zero-diff byte-exact PII redaction."""
    det = detect_pii_regex(text)
    merged = union_spans(det, extra_spans or [], text_len=len(text))
    parts: list[str] = []
    pos = 0
    for sp in merged:
        parts.append(text[pos : sp.start])
        parts.append(placeholder_fmt.format(label=sp.label))
        pos = sp.end
    parts.append(text[pos:])
    redacted = "".join(parts)
    if not verify_zero_diff(text, redacted, merged, placeholder_fmt=placeholder_fmt):
        raise ZeroDiffViolation("redacted output altered bytes outside designated PII spans")
    return RedactionResult(redacted_text=redacted, applied_spans=merged, zero_diff_verified=True)
