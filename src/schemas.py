"""Structured output schemas for the code review agents.

Every agent that talks to an LLM returns a Pydantic model so findings are
validated before they enter the review state. The synthesizer returns a
final consolidated review.

Design notes:
  * severity is a closed enum: Critical, High, Medium, Low.
  * file_path / line_number may be null when the model cannot evidence a
    location. Line numbers are never fabricated: if the model omits them
    they stay null, and any non-numeric or out-of-range line is neutralized
    in the defensive parser (see base.py's parse_helpers).
  * remediation is a short, actionable suggestion string.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


Severity = Literal["Critical", "High", "Medium", "Low"]

_SEVERITY_MAP = {
    "critical": "Critical",
    "high": "High",
    "medium": "Medium",
    "low": "Low",
}


class Finding(BaseModel):
    """A single code-review finding grounded in the diff."""

    category: str = Field(
        description="Short category, e.g. security, bug, performance."
    )
    severity: str = Field(
        description="One of Critical, High, Medium, Low."
    )
    file_path: str | None = Field(
        default=None, description="Path to the affected file in the repo."
    )
    line_number: int | None = Field(
        default=None, description="Line number (omit/None if not evidenced)."
    )
    title: str = Field(description="One-line summary of the issue.")
    explanation: str = Field(
        description="Evidence-backed explanation grounded in the diff."
    )
    remediation: str = Field(
        description="Concrete, actionable fix suggestion."
    )


class FindingReport(BaseModel):
    """Structured output from a specialized agent."""

    agent: str = Field(description="Agent that produced this report.")
    findings: list[Finding] = Field(
        default_factory=list, description="Zero or more findings."
    )


class PrioritizedFinding(Finding):
    """A finding after consolidation, with a normalized severity and rank."""

    rank: int = Field(
        default=0, ge=0, description="Sortable priority rank: 0 highest priority."
    )


class FinalReview(BaseModel):
    """Consolidated, prioritized output from the Final Reviewer."""

    summary: str = Field(description="Overall summary of the review.")
    prioritized_findings: list[PrioritizedFinding] = Field(
        default_factory=list, description="Findings deduplicated and prioritized."
    )
    counts: dict[str, int] = Field(
        default_factory=dict,
        description="Counts per severity (Critical/High/Medium/Low).",
    )
    coverage_notes: str | None = Field(
        default=None,
        description="Any caveats, e.g. files skipped or findings not evidenced.",
    )


def normalize_severity(value: object) -> Severity:
    """Normalize a raw severity string to a canonical value.

    Falls back to "Low" for unrecognized values rather than inventing a
    higher priority.
    """
    if not isinstance(value, str):
        return "Low"
    key = value.strip().lower()
    return _SEVERITY_MAP.get(key, "Low")  # type: ignore[return-value]


_SEVERITY_RANK = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}


def priority_rank(severity: Severity) -> int:
    """Return a sortable priority rank (0 = highest priority)."""
    return _SEVERITY_RANK.get(severity, 3)
