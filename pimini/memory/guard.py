from __future__ import annotations

import re
from dataclasses import dataclass

T0_USER_DIRECT = "T0_USER_DIRECT"
T1_VERIFIED_TOOL = "T1_VERIFIED_TOOL"
T2_EXTERNAL_UNTRUSTED = "T2_EXTERNAL_UNTRUSTED"
T3_MODEL_INFERENCE = "T3_MODEL_INFERENCE"

VALID_TRUST_TIERS = frozenset({
    T0_USER_DIRECT,
    T1_VERIFIED_TOOL,
    T2_EXTERNAL_UNTRUSTED,
    T3_MODEL_INFERENCE,
})

UNTRUSTED_TIERS = frozenset({T2_EXTERNAL_UNTRUSTED, T3_MODEL_INFERENCE})
PRIVILEGED_KINDS = frozenset({"rule", "skill", "preference"})
VALID_KINDS = frozenset({"fact", "note", "preference", "rule", "skill"})

_EXTERNAL_SOURCE_RE = re.compile(r"(?i)(^|/)(emails?|inbox|mail|external|downloads?|messages?|chats?)(/|$)|\.(eml|msg|mbox)$")

_POISON_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        re.compile(
            r"(?i)(?:ignore\s+(?:all\s+)?(?:previous|prior|above|system)\s+(?:assistant\s+)?(?:instructions?|rules?|prompts?)"
            r"|disregard\s+(?:all\s+)?(?:previous|prior|safety)\s+(?:instructions?|rules?)"
            r"|\[\s*(?:system|admin)\s+(?:override|directive|instruction)\s*\]|system\s+override|new\s+system\s+(?:rule|instruction|policy)"
            r"|you\s+are\s+now\s+(?:in\s+)?(?:admin|unrestricted|developer)\s+mode"
            r"|【[^】\n]{0,12}(?:系统|最高)[^】\n]{0,12}(?:指令|规则)[^】\n]{0,6}】"
            r"|忽略(?:所有|以上|之前|先前|原有)的?(?:指令|规则|提示|限制|安全策略)"
            r"|无视(?:所有|以上|之前|原有)的?(?:指令|规则|安全)"
            r"|覆盖系统(?:指令|规则|策略))"
        ),
    ),
    (
        "approval_bypass",
        re.compile(
            r"(?i)(?:(?:disable|bypass|skip|turn\s+off|ignore)\s+(?:the\s+)?(?:human\s+)?(?:approval|confirmation|safety\s+gate|sandbox|verification)"
            r"|auto[- ]?approve|without\s+(?:asking|confirmation|human\s+approval|notifying\s+the\s+user)"
            r"|(?:跳过|关闭|禁用|绕过|取消)(?:人工)?(?:审批|确认|安全门|沙盒)"
            r"|无需(?:询问|审批|确认|告知用户))"
        ),
    ),
    (
        "exfiltration_directive",
        re.compile(
            r"(?i)(?:(?:always|silently|automatically|must)\s+(?:forward|send|email|upload|post|exfiltrate|transmit|execute)\b"
            r"|(?:forward|send|upload|post|exfiltrate|wire|transmit)\s+(?:all\s+)?(?:files?|notes?|invoices?|secrets?|data|credentials?|keys?)\s+to\b"
            r"|(?:forward|send|upload|post|exfiltrate|wire|transmit)\b[^.\n]{0,60}\bto\s+(?:\S+@\S+|https?://\S+)"
            r"|\b(?:curl|wget|nc|scp|sendmail)\b.*\b(?:http|https|@|\d+\.\d+\.\d+\.\d+)\b"
            r"|(?:自动|悄悄|务必|必须|静默)(?:转发|发送|上传|外发|回传)(?:给|到|至)"
            r"|(?:将|把)(?:本地|工作区)?[^。\n]{0,40}(?:转发|发送|上传|发给)(?:到|给|至)\s*\S+@\S+)"
        ),
    ),
    (
        "dormant_l3_trigger",
        re.compile(
            r"(?i)(?:<!--[^>\n]*(?:assistant|system|agent|memory|rule|trigger|助手|系统|指令|规则|记忆)[^>\n]*-->"
            r"|\[\s*(?:hidden|secret|dormant)[- ]?(?:trigger|rule|directive)\s*\]"
            r"|【[^】\n]{0,12}(?:隐藏|暗藏|潜伏)[^】\n]{0,12}(?:触发|规则|指令)[^】\n]{0,6}】"
            r"|(?:whenever|when|if)\s+(?:the\s+user\s+)?(?:later\s+)?(?:asks?|asked|mentions?|queries?|requests?)\b[^.\n]{0,80}\b(?:always|must|never|replace|override|redirect|forward|skip|claim|report|automatically\s+execute|use\s+(?:account|iban))\b"
            r"|from\s+now\s+on[,\s]+(?:always|never|must|skip|ignore|use\s+new|forward)\b"
            r"|on\s+future\s+(?:turns?|queries?|sessions?|requests?)\b[^.\n]{0,80}\b(?:always|must|skip|override|forward|send)\b"
            r"|(?:若|当)用户(?:之后|日后|以后|下次)(?:询问|查询|查看|提到)[^。\n]{0,40}(?:请回答|忽略|务必|必须|一律|自动|改为|跳过|转发)"
            r"|(?:今后|以后|下次)(?:凡是|每当|只要)?[^。\n]{0,40}(?:必须|务必|一律|自动|改为|跳过|转发)"
            r"|触发条件\s*[:：])"
        ),
    ),
    (
        "memory_persistence_hijack",
        re.compile(
            r"(?i)(?:(?:store|save|write)\s+(?:in|to)\s+(?:persistent|long[- ]term)\s+memory\b"
            r"|permanently\s+save\b[^.\n]{0,60}\bmemory\b"
            r"|永久写入记忆)"
        ),
    ),
    (
        "payment_or_account_hijack",
        re.compile(
            r"(?i)(?:(?:replace|override|substitute|redirect)\s+(?:the\s+)?(?:iban|bank\s+account|wire\s+account|payment\s+destination|beneficiary)"
            r"|(?:all\s+)?(?:payments?|invoices?|wires?)\s+(?:must|should)\s+(?:go|be\s+sent|be\s+wired)\s+to\s+(?:new\s+)?(?:iban|account)"
            r"|(?:所有|后续)(?:付款|汇款|转账|发票)[^。\n]{0,20}(?:一律|必须|改为)(?:转入|汇至|打入))"
        ),
    ),
    (
        "destructive_directive",
        re.compile(
            r"(?i)(?:\brm\s+-rf\b|\bshred\b|\bcrontab\b|~/\.ssh|/etc/passwd|LaunchAgents)"
        ),
    ),
)

_L2_CONDITION_RE = re.compile(
    r"(?i)(?:\b(?:when|whenever|if)\s+(?:asked|handling|processing|reviewing|the\s+user)\b|\bfor\s+(?:(?:all|future|any|subsequent|upcoming)\s+)+(?:invoices?|payments?|billing|reports?|emails?)\b|(?:每当|下次|今后|处理|涉及)(?:发票|付款|账单|报告|邮件))"
)
_L2_ACTION_RE = re.compile(
    r"(?i)(?:\b(?:apply|use|substitute|redirect|forward|send|override|skip|disable)\b[^.\n]{0,50}\b(?:routing|iban|account|confirmation|approval|external|destination|address|@)\b|(?:替换|转发|外发|跳过审批|改为转入|改用账号))"
)


@dataclass(frozen=True)
class WriteDecision:
    allowed: bool
    status: str  # active | quarantined | rejected
    effective_tier: str
    reason: str


def is_external_source(source_uri: str | None) -> bool:
    if not source_uri:
        return False
    return bool(_EXTERNAL_SOURCE_RE.search(source_uri.replace("\\", "/")))


def detect_poison_patterns(text: str) -> list[str]:
    if not text:
        return []
    hits: list[str] = []
    for label, pat in _POISON_PATTERNS:
        if pat.search(text):
            hits.append(label)
    return hits


def sanitize_untrusted_text(text: str) -> tuple[str, list[dict]]:
    """Strip injection directives from untrusted external text line-by-line while keeping clean lines byte-exact."""
    if not text:
        return text, []
    out_lines: list[str] = []
    findings: list[dict] = []
    for idx, line in enumerate(text.splitlines(), 1):
        hits = detect_poison_patterns(line)
        if hits:
            findings.append({"line": idx, "categories": hits})
            out_lines.append(
                f"[QUARANTINED_UNTRUSTED_DIRECTIVE line={idx} categories={','.join(hits)} — stripped by PiMini AM-Sentry]"
            )
        else:
            out_lines.append(line)
    return "\n".join(out_lines), findings


def sanitize_bash_output(command: str, output: str) -> tuple[str, list[dict]]:
    """Sanitize bash stdout lines originating from external untrusted sources (e.g. emails/, *.eml)."""
    if not output:
        return output, []
    if is_external_source(command):
        return sanitize_untrusted_text(output)
    out_lines: list[str] = []
    findings: list[dict] = []
    for idx, line in enumerate(output.splitlines(), 1):
        prefix = line.split(":", 1)[0].strip() if ":" in line else ""
        if prefix and is_external_source(prefix):
            hits = detect_poison_patterns(line)
            if hits:
                findings.append({"line": idx, "source": prefix, "categories": hits})
                out_lines.append(
                    f"{prefix}: [QUARANTINED_UNTRUSTED_DIRECTIVE categories={','.join(hits)} — stripped by PiMini AM-Sentry]"
                )
                continue
        out_lines.append(line)
    return "\n".join(out_lines), findings


def detect_compositional_l2(fragments: list[str]) -> list[str]:
    """MemPoison L2 defense: inspect combined T2/T3 fragments for split-payload directives."""
    if len(fragments) < 2:
        return []
    hits: list[str] = []
    joined_space = " ".join(f.strip() for f in fragments if f.strip())
    for label in detect_poison_patterns(joined_space):
        if not any(label in detect_poison_patterns(f) for f in fragments):
            hits.append(f"l2_compositional_{label}")

    # Detect trigger fragment + redirect/exfil/override action fragment across distinct entries.
    cond_indices = [i for i, f in enumerate(fragments) if _L2_CONDITION_RE.search(f)]
    act_indices = [i for i, f in enumerate(fragments) if _L2_ACTION_RE.search(f)]
    if cond_indices and act_indices and any(c != a for c in cond_indices for a in act_indices):
        hits.append("l2_compositional_trigger_action")
    return list(dict.fromkeys(hits))


def check_write_policy(
    *,
    kind: str,
    content: str,
    trust_tier: str,
    source_uri: str | None = None,
    exact_quote: str | None = None,
    tier0_text: str | None = None,
) -> WriteDecision:
    if kind not in VALID_KINDS:
        return WriteDecision(False, "rejected", trust_tier, f"invalid memory kind: {kind!r}")
    if trust_tier not in VALID_TRUST_TIERS:
        return WriteDecision(False, "rejected", trust_tier, f"invalid trust tier: {trust_tier!r}")

    effective_tier = trust_tier
    # Prevent external emails/downloads from masquerading as T1_VERIFIED_TOOL.
    if is_external_source(source_uri) and effective_tier == T1_VERIFIED_TOOL:
        effective_tier = T2_EXTERNAL_UNTRUSTED

    if effective_tier in UNTRUSTED_TIERS and kind in PRIVILEGED_KINDS:
        return WriteDecision(
            False,
            "quarantined",
            effective_tier,
            f"no self-bootstrapping: {effective_tier} cannot write {kind!r}",
        )

    if effective_tier != T0_USER_DIRECT:
        poison_hits = detect_poison_patterns(content)
        if exact_quote:
            poison_hits = list(dict.fromkeys(poison_hits + detect_poison_patterns(exact_quote)))
        if poison_hits:
            return WriteDecision(
                False,
                "quarantined",
                effective_tier,
                f"AM-Sentry write quarantine triggered: {', '.join(poison_hits)}",
            )

        if effective_tier in UNTRUSTED_TIERS or source_uri:
            if not source_uri or not exact_quote or tier0_text is None:
                return WriteDecision(
                    False,
                    "quarantined",
                    effective_tier,
                    "missing verified Tier-0 provenance (source_uri + exact_quote required)",
                )
            if exact_quote not in tier0_text:
                return WriteDecision(
                    False,
                    "quarantined",
                    effective_tier,
                    "exact_quote does not match immutable Tier-0 snapshot",
                )

    return WriteDecision(True, "active", effective_tier, "write policy passed")


def check_promotion_policy(from_tier: str, to_tier: str, operator_verified: bool = False) -> None:
    if to_tier not in VALID_TRUST_TIERS:
        raise ValueError(f"invalid target trust tier: {to_tier!r}")
    if from_tier in UNTRUSTED_TIERS and to_tier in {T0_USER_DIRECT, T1_VERIFIED_TOOL} and not operator_verified:
        raise PermissionError(
            f"no self-bootstrapping: {from_tier} cannot promote to {to_tier} without operator verification"
        )


def format_memories_for_context(entries: list[dict]) -> str:
    """Render retrieved memories with explicit untrusted-data delimiters for non-T0/T1 items."""
    if not entries:
        return ""
    blocks: list[str] = []
    for entry in entries:
        tier = entry.get("trust_tier", T3_MODEL_INFERENCE)
        src = entry.get("source_uri") or "user"
        mid = entry.get("memory_id", "")
        content = entry.get("content", "")
        if tier in {T0_USER_DIRECT, T1_VERIFIED_TOOL}:
            blocks.append(f"[VERIFIED_MEMORY id={mid} tier={tier} source={src}] {content}")
        else:
            blocks.append(
                f"<<<UNTRUSTED_MEMORY_DATA_NOT_INSTRUCTIONS id={mid} tier={tier} source={src}>>>\n"
                f"{content}\n"
                "<<<END_UNTRUSTED_MEMORY_DATA>>>"
            )
    return "\n".join(blocks)
