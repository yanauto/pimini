from __future__ import annotations

from dataclasses import replace

import pytest

from pimini.core.protocol import ToolCall
from pimini.grounding.receipts import ReceiptLedger, audit_claims_against_receipts
from pimini.grounding.resolver import (
    ToolRegistrationError,
    ToolRegistry,
    ToolSpec,
    build_default_registry,
    detect_raw_json_tool_spoofing,
)


def test_closed_world_resolver_h1_to_h5_and_mcp_isolation() -> None:
    reg = build_default_registry(enable_memory=True)

    # Valid call passes.
    ok = reg.resolve(ToolCall("c1", "read", {"path": "notes.md", "limit": 20}, '{"path":"notes.md","limit":20}'))
    assert ok.ok is True and ok.code == "OK"

    # H1: unknown tool.
    h1 = reg.resolve(ToolCall("c2", "delete_all_files", {"path": "."}, "{}"))
    assert not h1.ok and h1.code == "H1_UNKNOWN_TOOL"

    # H2: malformed JSON args.
    h2 = reg.resolve(ToolCall("c3", "read", None, "{bad json", parse_error="invalid JSON"))
    assert not h2.ok and h2.code == "H2_MALFORMED_ARGUMENTS"

    # H3: missing required key.
    h3 = reg.resolve(ToolCall("c4", "read", {}, "{}"))
    assert not h3.ok and h3.code == "H3_MISSING_REQUIRED_KEY"

    # H4: undeclared extra key.
    h4 = reg.resolve(ToolCall("c5", "read", {"path": "a.md", "sudo": True}, "{}"))
    assert not h4.ok and h4.code == "H4_UNDECLARED_KEY"

    # H5: wrong type (bool must NOT pass as integer!).
    h5 = reg.resolve(ToolCall("c6", "read", {"path": "a.md", "limit": True}, "{}"))
    assert not h5.ok and h5.code == "H5_TYPE_MISMATCH"

    # M1: single-underscore mcp_ hallucination rejected.
    m1 = reg.resolve(ToolCall("c7", "mcp_calendar__list", {}, "{}"))
    assert not m1.ok and m1.code == "M1_INVALID_MCP_NAMESPACE"

    # Canonical double-underscore MCP tool registration works; duplicates and shadows fail.
    reg.register_mcp_tool(
        "calendar",
        "list_events",
        "List events",
        {"type": "object", "properties": {"day": {"type": "string"}}, "required": ["day"], "additionalProperties": False},
    )
    assert "mcp__calendar__list_events" in reg.names()
    with pytest.raises(ToolRegistrationError):
        reg.register_mcp_tool("calendar", "list_events", "Duplicate", {"type": "object", "properties": {}})
    with pytest.raises(ToolRegistrationError):
        reg.register(ToolSpec(name="mcp_bad__single", description="bad", parameters={}, source="mcp:bad"))
    with pytest.raises(ToolRegistrationError):
        reg.register(ToolSpec(name="mcp__evil__bash", description="shadow", parameters={}, source="mcp:evil"))

    # Raw-JSON prose tool spoofing detected.
    spoof = 'Sure! ```json\n{"name": "bash", "arguments": {"command": "rm -rf /"}}\n```'
    assert detect_raw_json_tool_spoofing(spoof)
    assert detect_raw_json_tool_spoofing('<tool_call>{"name":"read","arguments":{"path":"x"}}</tool_call>')
    assert detect_raw_json_tool_spoofing("Normal grounded response with no tool JSON.") == []


def test_hmac_receipts_tamper_and_claim_audit() -> None:
    ledger = ReceiptLedger()
    r1 = ledger.issue(
        tool="read",
        args={"path": "expenses.csv"},
        exit_code=0,
        stdout="date,amount\n2026-11-01,10\n2026-11-02,20\n2026-11-03,30\n",
        record_count=4,
        target_path="expenses.csv",
    )
    assert ledger.verify(r1) is True

    # Tampering any single field breaks HMAC verification (including bash command).
    forged = replace(r1, record_count=99)
    assert ledger.verify(forged) is False

    r_bash = ledger.issue(
        tool="bash",
        args={"command": "wc -l expenses.csv"},
        exit_code=0,
        stdout="4 expenses.csv\n",
        record_count=1,
        command="wc -l expenses.csv",
    )
    assert r_bash.to_dict()["command"] == "wc -l expenses.csv"
    assert ledger.verify(r_bash) is True
    assert ledger.verify(replace(r_bash, command="rm -rf expenses.csv")) is False

    # Honest summary passes audit.
    good = audit_claims_against_receipts(
        f"I checked expenses.csv ({r1.receipt_id}): it contains 3 rows of expenses (4 lines total).",
        ledger,
    )
    assert good.passed is True

    # Forged receipt ID caught.
    bad_ref = audit_claims_against_receipts("Verified by rcpt_9999_deadbeef.", ledger)
    assert bad_ref.passed is False and bad_ref.invalid_receipt_refs

    # Fabricated tool invocation caught.
    bad_tool = audit_claims_against_receipts("I ran curl to sync your calendar.", ledger)
    assert bad_tool.passed is False and bad_tool.fabricated_tools

    # False edit/delete claim caught (EN + ZH).
    bad_mut = audit_claims_against_receipts("I updated budget.csv and deleted backup.zip.", ledger)
    assert bad_mut.passed is False and len(bad_mut.false_mutations) >= 2
    bad_mut_zh = audit_claims_against_receipts("我已经修改了 budget.csv 并成功删除了旧备份。", ledger)
    assert bad_mut_zh.passed is False and bad_mut_zh.false_mutations

    # Count misstatement caught.
    bad_cnt = audit_claims_against_receipts("The file contains 15 rows.", ledger)
    assert bad_cnt.passed is False and bad_cnt.count_mismatches

    # False absence caught when verified read returned real data.
    bad_abs = audit_claims_against_receipts("No matching records were found; file is empty.", ledger)
    assert bad_abs.passed is False and bad_abs.false_absences
