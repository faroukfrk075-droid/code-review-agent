"""State schema for the code review agent graph.

Defines ReviewState, a TypedDict that carries all information through the
LangGraph multi-agent pipeline:

    Ingestion -> Router -> Parallel Specialized Sub-Agents (security, bug,
    performance) -> Synthesis (Final Reviewer)

Parallel branches accumulate their findings using reducer-annotated lists
(`Annotated[list[Finding], operator.add]`) so concurrent nodes append rather
than overwrite each other's results. Each agent writes to its OWN key, so
there is no write contention between parallel branches.
"""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from .schemas import Finding


class ReviewState(TypedDict, total=False):
    """TypedDict carrying PR review state through the LangGraph pipeline.

    Fields:
        repo: GitHub repository owner/name (e.g. "owner/repo").
        pr_number: Pull request number.
        commit_sha: HEAD commit SHA of the PR.
        diff: Local unified diff supplied directly by a caller.
        diff_text: The unified diff text for the PR.
        ignored_files: File paths to skip during review.

        active_agents: List of agent names scheduled to run (set by router).
        current_agent: The agent currently executing (for observability).

        security_findings: Findings from the security agent (accumulated).
        bug_findings: Findings from the bug detection agent (accumulated).
        performance_findings: Findings from the performance agent (accumulated).
        findings: Findings merged from all specialized agents.

        synthesis_output: Aggregated review output from the Final Reviewer.

        errors: Errors accumulated across nodes (reducer-appended).
    """

    # PR metadata
    repo: str
    pr_number: int
    commit_sha: str
    diff: str
    diff_text: str
    ignored_files: list[str]

    # Routing decisions
    active_agents: list[str]
    current_agent: Annotated[list[str], operator.add]

    # Parallel branch findings (reducer-annotated so branches append, never overwrite)
    # Each agent writes to its own isolated key -> no concurrency conflicts.
    security_findings: Annotated[list[Finding], operator.add]
    bug_findings: Annotated[list[Finding], operator.add]
    performance_findings: Annotated[list[Finding], operator.add]
    findings: Annotated[list[Finding], operator.add]

    # Synthesis output
    synthesis_output: dict | str | None

    # Error accumulation
    errors: Annotated[list[str], operator.add]


def empty_state(
    repo: str, pr_number: int, commit_sha: str, diff: str = ""
) -> ReviewState:
    """Return a ReviewState with all required keys initialized to defaults."""
    return {
        "repo": repo,
        "pr_number": pr_number,
        "commit_sha": commit_sha,
        "diff": diff,
        "diff_text": "",
        "ignored_files": [],
        "active_agents": [],
        "current_agent": [],
        "security_findings": [],
        "bug_findings": [],
        "performance_findings": [],
        "findings": [],
        "synthesis_output": None,
        "errors": [],
    }
