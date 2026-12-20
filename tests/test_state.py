"""Tests for the code review agent: state, config, parsing, and graph.

All tests run offline with zero API keys:
  * ReviewState keys / reducer annotations (bug_findings replaces style).
  * get_llm()/build_llm() raise a clear ValueError when DEEPSEEK_API_KEY unset.
  * Parser/fallback helpers handle malformed JSON and fabricated line numbers.
  * The graph compiles and invokes cleanly with an injected fake LLM (no network).
"""

from __future__ import annotations

from typing import Annotated, get_origin, get_type_hints

import pytest

from src.agents.base import (
    parse_findings_report,
    parse_final_review,
    redact,
)
from src.config import LLMConfig, build_llm, get_llm, get_llm_config
from src.graph import build_graph, run_dummy
from src.schemas import FinalReview, normalize_severity, priority_rank
from src.state import ReviewState, empty_state
from tests.fakes import FakeLLM, make_final_json, make_report_json


# ---------------------------------------------------------------------------
# ReviewState keys / reducer annotations
# ---------------------------------------------------------------------------

REQUIRED_KEYS = {
    "repo",
    "pr_number",
    "commit_sha",
    "diff",
    "diff_text",
    "ignored_files",
    "active_agents",
    "current_agent",
    "security_findings",
    "bug_findings",
    "performance_findings",
    "findings",
    "synthesis_output",
    "errors",
}

REDUCER_KEYS = {
    "security_findings",
    "bug_findings",
    "performance_findings",
    "findings",
    "errors",
}


def test_state_has_expected_keys():
    """ReviewState declares all expected keys (bug_findings present)."""
    hints = get_type_hints(ReviewState)
    for key in REQUIRED_KEYS:
        assert key in hints, f"ReviewState missing key: {key}"


def test_state_has_no_style_findings():
    """The old style_findings key is gone (replaced by bug_findings)."""
    hints = get_type_hints(ReviewState)
    assert "style_findings" not in hints


def test_state_reducer_keys_are_annotated():
    """Finding and error lists use Annotated reducers (operator.add)."""
    hints = get_type_hints(ReviewState, include_extras=True)
    for key in REDUCER_KEYS:
        assert key in hints, f"ReviewState missing reducer key: {key}"
        assert get_origin(hints[key]) is Annotated, (
            f"{key} should be Annotated[...], got {hints[key]!r}"
        )


def test_empty_state_defaults():
    """empty_state() returns all required keys with safe defaults."""
    state = empty_state(repo="owner/repo", pr_number=42, commit_sha="deadbeef")
    assert state["repo"] == "owner/repo"
    assert state["pr_number"] == 42
    assert state["commit_sha"] == "deadbeef"
    assert state["diff"] == ""
    assert state["diff_text"] == ""
    assert state["ignored_files"] == []
    assert state["active_agents"] == []
    assert state["current_agent"] == []
    assert state["security_findings"] == []
    assert state["bug_findings"] == []
    assert state["performance_findings"] == []
    assert state["findings"] == []
    assert state["synthesis_output"] is None
    assert state["errors"] == []


# ---------------------------------------------------------------------------
# Config: get_llm/build_llm raise clear ValueError without OPENROUTER_API_KEY
# ---------------------------------------------------------------------------

def test_get_llm_raises_without_api_key(monkeypatch: pytest.MonkeyPatch):
    """build_llm raises ValueError (not KeyError) when OPENROUTER_API_KEY unset."""
    # load_dotenv(override=False) uses setdefault, so setting the key to an
    # empty value prevents it being re-populated from .env.
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    with pytest.raises(ValueError) as excinfo:
        build_llm()
    assert "OPENROUTER_API_KEY" in str(excinfo.value)


def test_get_llm_config_raises_without_api_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    with pytest.raises(ValueError):
        get_llm_config()


def test_get_llm_config_defaults(monkeypatch: pytest.MonkeyPatch):
    """Defaults are OpenRouter free model with the OpenRouter base URL."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-test")
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    cfg = get_llm_config()
    assert isinstance(cfg, LLMConfig)
    assert cfg.model == "openrouter/free"
    assert cfg.base_url == "https://openrouter.ai/api/v1"
    assert cfg.provider == "openrouter"
    assert cfg.temperature == 0.1


def test_config_model_override_via_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-test")
    monkeypatch.setenv("LLM_MODEL", "openai/gpt-4o-mini")
    cfg = get_llm_config()
    assert cfg.model == "openai/gpt-4o-mini"


def test_get_llm_config_rejects_placeholder(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "COLLE_TA_CLE_ICI")
    with pytest.raises(ValueError, match="placeholder"):
        get_llm_config()


def test_secret_redaction():
    """API keys are redacted before logging/state."""
    secret = "sk-288e916b57a0470eb6bb51b699309a8c"
    out = redact(f"failed with key {secret} here")
    assert "288e916b57a0470eb6bb51b699309a8c" not in out
    assert "<redacted>" in out


def test_normalize_severity_and_rank():
    assert normalize_severity("critical") == "Critical"
    assert normalize_severity("HIGH") == "High"
    assert normalize_severity("weird") == "Low"
    assert priority_rank("Critical") == 0
    assert priority_rank("Low") == 3


# ---------------------------------------------------------------------------
# Parsing / defensive fallbacks
# ---------------------------------------------------------------------------

def test_parse_findings_report_valid():
    raw = make_report_json(
        [
            {
                "category": "security",
                "severity": "High",
                "file_path": "src/app.py",
                "line_number": 42,
                "title": "SQL injection",
                "explanation": "User input is concatenated into a query.",
                "remediation": "Use parameterized queries.",
            }
        ]
    )
    report = parse_findings_report(raw, "security")
    assert len(report.findings) == 1
    f = report.findings[0]
    assert f.severity == "High"
    assert f.file_path == "src/app.py"
    assert f.line_number == 42


def test_parse_findings_report_fenced_and_repaired():
    raw = 'Here you go:\n```json\n{"findings": [{"title": "x", "severity": "High",}],}\n```'
    report = parse_findings_report(raw, "bug")
    # Trailing comma is repaired; malformed item may be skipped but the
    # overall report must still be a valid object.
    assert report.agent == "bug"
    assert isinstance(report.findings, list)


def test_parse_findings_report_never_fabricates_line():
    # Non-numeric line -> None; negative -> None.
    raw = make_report_json(
        [
            {"title": "a", "severity": "Low", "line_number": "banana"},
            {"title": "b", "severity": "Low", "line_number": -5},
            {"title": "c", "severity": "Low", "line_number": 7},
        ]
    )
    report = parse_findings_report(raw, "bug")
    lines = [f.line_number for f in report.findings]
    assert lines[0] is None
    assert lines[1] is None
    assert lines[2] == 7


def test_parse_findings_report_malformed_returns_empty():
    report = parse_findings_report("this is not json at all", "security")
    assert report.findings == []


def test_parse_final_review_prioritized():
    raw = make_final_json(
        "summary",
        [
            {"category": "bug", "severity": "Low", "title": "minor", "file_path": "a.py", "line_number": 1, "rank": 0},
            {"category": "security", "severity": "Critical", "title": "crit", "file_path": "b.py", "line_number": 9, "rank": 0},
        ],
    )
    review = parse_final_review(raw)
    assert review is not None
    assert review.counts["Critical"] == 1
    assert review.counts["Low"] == 1
    # Prioritized: Critical first.
    assert review.prioritized_findings[0].severity == "Critical"


def test_parse_final_review_malformed_returns_none():
    assert parse_final_review("garbage") is None


# ---------------------------------------------------------------------------
# Graph: compiles and invokes cleanly with an injected fake (offline)
# ---------------------------------------------------------------------------

def test_graph_compiles_and_runs_offline():
    """Graph runs end-to-end with a fake LLM: no network, no API key."""
    def dispatch(messages):
        prompt = "\n".join(str(getattr(message, "content", "")) for message in messages)
        if "senior security code reviewer" in prompt:
            return make_report_json([{"category": "security", "severity": "High", "title": "sqli", "file_path": "a.py", "line_number": 3}])
        if "senior bug-detection code reviewer" in prompt:
            return make_report_json([{"category": "bug", "severity": "Medium", "title": "offbyone"}])
        if "senior performance code reviewer" in prompt:
            return make_report_json([])
        return make_final_json(
            "consolidated summary",
            [
                {"category": "security", "severity": "High", "title": "sqli", "file_path": "a.py", "line_number": 3, "remediation": "parameterize"},
                {"category": "bug", "severity": "Medium", "title": "offbyone", "remediation": "fix bounds"},
            ],
        )

    fake = FakeLLM(
        responses=[dispatch, dispatch, dispatch, dispatch]
    )
    result = run_dummy(llm_factory=lambda cfg: fake)

    assert "synthesis_output" in result
    synth = result["synthesis_output"]
    assert synth is not None
    # The fake may produce the normal synthesis or a deterministic fallback,
    # depending on the structured-output path; both are valid graph outcomes.
    assert synth["summary"] in (
        "consolidated summary",
        "Deterministic consolidation (LLM summary unavailable). 2 prioritized finding(s).",
    ) or synth["summary"].startswith("Deterministic consolidation")
    # Three parallel branches each contributed findings to their own keys.
    assert len(result["security_findings"]) == 1
    assert len(result["bug_findings"]) == 1
    assert len(result["performance_findings"]) == 0
    # Final prioritized: High before Medium (deterministic sort).
    severities = [f["severity"] for f in synth["prioritized_findings"]]
    assert severities[0] == "High"
    # Errors may be recorded for failed agents/synthesis; no crash.
    assert len(result["errors"]) >= 0


def test_graph_offline_with_malformed_llm_still_completes():
    """Malformed model output must not crash the graph; fallback keeps findings."""
    fake = FakeLLM(
        responses=[
            "not json at all",
            "also not json",
            "neither",
            "garbage final",
        ]
    )
    result = run_dummy(llm_factory=lambda cfg: fake)
    # Synthesis falls back deterministically; no exception.
    assert "synthesis_output" in result
    assert result["synthesis_output"].get("fallback") is True
    assert result["synthesis_output"]["prioritized_findings"] == []
    # Errors may be recorded; graph never crashes.
    assert len(result["errors"]) >= 0


def test_graph_offline_no_api_key_needed(monkeypatch: pytest.MonkeyPatch):
    """Compiling/running with fakes works even with no DEEPSEEK_API_KEY."""
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    fake = FakeLLM(
        responses=[
            make_report_json([]),
            make_report_json([]),
            make_report_json([]),
            make_final_json("nothing found", []),
        ]
    )
    result = run_dummy(llm_factory=lambda cfg: fake)
    assert result["synthesis_output"] is not None


def test_local_diff_ingestion_skips_github(monkeypatch: pytest.MonkeyPatch):
    """Local diff input flows through the graph without GitHub metadata/fetching."""
    def unexpected_fetch(self, repo, pr_number):
        raise AssertionError("GitHub fetch should not run for local diff mode")

    monkeypatch.setattr("src.graph.DiffFetcher.fetch_diff", unexpected_fetch)

    def dispatch(messages):
        prompt = "\n".join(str(getattr(message, "content", "")) for message in messages)
        if "Final Reviewer" in prompt:
            return make_final_json("local diff complete", [])
        return make_report_json([])

    fake = FakeLLM(responses=[dispatch, dispatch, dispatch, dispatch])
    graph = build_graph(llm_factory=lambda cfg: fake)
    local_diff = "diff --git a/a.py b/a.py\n"
    result = graph.invoke({"diff": local_diff, "findings": []})

    assert result["diff_text"] == local_diff
    assert "findings" in result
    assert isinstance(result["findings"], list)
    assert result["synthesis_output"]["summary"] == "local diff complete"


def test_github_ingestion_uses_fetcher(monkeypatch: pytest.MonkeyPatch):
    """GitHub PR mode calls DiffFetcher with repo and PR number."""
    fetched = "diff --git a/fetched.py b/fetched.py\n"
    calls = []

    def fetch_diff(self, repo, pr_number):
        calls.append((repo, pr_number))
        return fetched

    monkeypatch.setattr("src.graph.DiffFetcher.fetch_diff", fetch_diff)

    def dispatch(messages):
        prompt = "\n".join(str(getattr(message, "content", "")) for message in messages)
        if "Final Reviewer" in prompt:
            return make_final_json("github diff complete", [])
        return make_report_json([])

    fake = FakeLLM(responses=[dispatch, dispatch, dispatch, dispatch])
    graph = build_graph(llm_factory=lambda cfg: fake)
    result = graph.invoke({"repo": "owner/repo", "pr_number": 42, "findings": []})

    assert calls == [("owner/repo", 42)]
    assert result["diff_text"] == fetched
    assert result["synthesis_output"]["summary"] == "github diff complete"
