from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from pimini.grounding.citations import verify_citations
from pimini.grounding.pii import (
    PIISpan,
    cn_resident_id_valid,
    luhn_valid,
    redact_pii,
    verify_zero_diff,
)
from pimini.grounding.watchdog import HeuristicWatchdog, LlamaServerWatchdog, NoopWatchdog


def test_verbatim_citation_verifier_en_zh_and_unverified_tags(work_root: Path) -> None:
    ws = work_root / "ws"
    ws.mkdir()
    doc = ws / "notes.md"
    content = "Monthly rent is $1,850 due on the 1st.\n季度运维预算上限为 42,500 元。\n"
    doc.write_text(content, encoding="utf-8")
    sha = hashlib.sha256(content.encode("utf-8")).hexdigest()

    text = (
        f'Rent fact [cite: notes.md | "Monthly rent is $1,850" | sha256:{sha[:10]}]. '
        'Chinese fact [cite: notes.md | “季度运维预算上限为 42,500 元”]. '
        'Hallucinated quote [cite: notes.md | "Monthly rent is $9,999"]. '
        'Missing file [cite: ghost.md | "anything"]. '
        'Escape attempt [cite: ../outside.txt | "x"].'
    )
    report = verify_citations(text, ws)
    assert report.verified_count == 2
    assert report.unverified_count == 3
    assert report.missing_file_count == 1
    assert report.elapsed_ms < 50.0
    assert "[UNVERIFIED:unverified_quote]" in report.annotated_text
    assert "[UNVERIFIED:missing_file]" in report.annotated_text
    assert "[UNVERIFIED:path_escape]" in report.annotated_text

    # Structured JSON citations work too.
    jrep = verify_citations(
        "",
        ws,
        structured_citations=[
            {"path": "notes.md", "exact_quote": "Monthly rent is $1,850", "file_sha256": sha},
            {"path": "notes.md", "exact_quote": "Monthly rent is $1,850", "file_sha256": "00000000"},
        ],
    )
    assert jrep.verified_count == 1
    assert jrep.checks[1].status == "sha256_mismatch"

    # Escaped \n multi-line verbatim quotes verify iff exact consecutive lines exist on disk.
    multi_ok = verify_citations(
        r'Multi [cite: notes.md | "Monthly rent is $1,850 due on the 1st.\n季度运维预算上限为 42,500 元。"]',
        ws,
    )
    assert multi_ok.verified_count == 1
    multi_bad = verify_citations(
        r'Multi [cite: notes.md | "Monthly rent is $1,850 due on the 1st.\n季度运维预算上限为 99,999 元。"]',
        ws,
    )
    assert multi_bad.verified_count == 0 and multi_bad.checks[0].status == "unverified_quote"


def test_pii_checksums_union_and_zero_diff_exactness() -> None:
    # Construct valid synthetic checksum test values (never real personal data).
    assert luhn_valid("4111111111111111") is True
    assert luhn_valid("4111111111111112") is False

    # Valid synthetic GB 11643 CN ID: check digit for 11010519900101001 is '0'.
    assert cn_resident_id_valid("110105199001010010") is True
    assert cn_resident_id_valid("11010519900101001X") is False

    # Assemble synthetic secret patterns at runtime so static secret scanners / push protection stay clean.
    syn_aws = "AKIA" + "IOSFODNN7EXAMPLE"
    syn_hf = "hf_" + "a" * 28
    syn_oai = "sk-" + "proj-" + "b" * 28
    syn_gh = "ghp_" + "c" * 28
    syn_pem = "-----BEGIN " + "RSA PRIVATE KEY-----\nMIIEFAKEKEYDATA\n-----END " + "RSA PRIVATE KEY-----"

    sample = (
        "Keep exact prefix: 你好世界!\n"
        "Email: alice.demo@example.org\n"
        "Phone: 13800138000\n"
        "Card: 4111-1111-1111-1111\n"
        "ID: 110105199001010010\n"
        f"AWS: {syn_aws}\n"
        f"HF: {syn_hf}\n"
        f"OAI: {syn_oai}\n"
        f"GH: {syn_gh}\n"
        f"PEM:\n{syn_pem}\n"
        "Semantic secret: ProjectBlueFalcon-99\n"
        "Keep exact suffix: OK."
    )
    sem_idx = sample.index("ProjectBlueFalcon-99")
    extra = [PIISpan(sem_idx, sem_idx + len("ProjectBlueFalcon-99"), "PROJECT_CODE", "llm_offset")]

    res = redact_pii(sample, extra_spans=extra)
    assert res.zero_diff_verified is True
    for leaked in (
        "alice.demo@example.org",
        "13800138000",
        "4111-1111-1111-1111",
        "110105199001010010",
        syn_aws,
        syn_hf,
        syn_oai,
        syn_gh,
        "MIIEFAKEKEYDATA",
        "ProjectBlueFalcon-99",
    ):
        assert leaked not in res.redacted_text
    assert "Keep exact prefix: 你好世界!" in res.redacted_text
    assert "Keep exact suffix: OK." in res.redacted_text

    # Mutating a single byte outside redacted spans MUST fail verify_zero_diff.
    corrupted = res.redacted_text.replace("Keep exact suffix: OK.", "Keep exact suffix: OK!")
    assert verify_zero_diff(sample, corrupted, res.applied_spans) is False


def test_watchdog_backends(make_mock_server) -> None:
    noop = NoopWatchdog()
    assert noop.check("any", "any").verdict == "SUPPORTED"

    heur = HeuristicWatchdog()
    assert heur.check("Budget cap is 42500 RMB", "Approved Hardware Budget Cap: 42500 RMB").verdict == "SUPPORTED"
    assert heur.check("Budget cap is 99999 RMB", "Approved Hardware Budget Cap: 42500 RMB").verdict == "CONTRADICTED"

    def handler(body: dict, idx: int) -> dict:
        return {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": '{"verdict":"SUPPORTED","score":0.94,"reason":"exact match"}',
                    },
                }
            ]
        }

    srv = make_mock_server(handler)
    wd_chat = LlamaServerWatchdog(srv.base_url, "watchdog-2b", mode="chat")
    assert wd_chat.check("claim", "evidence").verdict == "SUPPORTED"

    wd_s1 = LlamaServerWatchdog(srv.base_url, "watchdog-2b", mode="systemone")
    assert wd_s1.check("claim", "evidence").verdict == "SUPPORTED"
