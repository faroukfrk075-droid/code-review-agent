"""Final Reviewer / Synthesizer (LLM-backed, structured output).

Consolidates findings from the parallel specialized agents: deduplicates,
prioritizes (Critical > High > Medium > Low), and produces a final structured
review. Uses a `FinalReview` schema with a defensive parser and a
deterministic fallback that reproduces the collected findings when the LLM
output is malformed or the API fails (so the review is never lost).
"""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.language_models import BaseLanguageModel

from ..schemas import (
    FinalReview,
    Finding,
    PrioritizedFinding,
    normalize_severity,
    priority_rank,
)
from ..state import ReviewState
from .base import (
    BaseAgent,
    invoke_structured,
    parse_final_review,
    redact,
    _sanitize_line,
    _sanitize_path,
)

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are the Final Reviewer for a pull request code review.

You will receive findings from specialized agents (security, bug, performance).
Your job is to:
- Deduplicate near-identical findings (keep the most specific/strongest one).
- Prioritize by severity: Critical, then High, then Medium, then Low.
- Produce a concise overall summary and coverage notes (e.g. files skipped,
  anything not evidenced, any agent errors).
- Do NOT invent new issues that were not provided. If evidence is thin, say so
  in coverage_notes rather than escalating.

Rules:
- Preserve the original evidence for each kept finding (file_path, line_number,
  title, explanation, remediation). Never fabricate line numbers or paths.
- severity must be one of: Critical, High, Medium, Low.
- Return ONLY a JSON object matching:
  {"summary": "...",
   "prioritized_findings": [{"category": "...", "severity": "Critical|High|Medium|Low",
    "file_path": "...", "line_number": N, "title": "...",
    "explanation": "...", "remediation": "..."}],
   "coverage_notes": "..."}
- If you cannot produce valid output, the system will fall back to a
  deterministic consolidation of the provided findings.
"""


class SynthesizerAgent(BaseAgent):
    """Final Reviewer that consolidates and prioritizes findings.

    Writes `synthesis_output` (a dict summarizing the final review). Falls
    back to a deterministic consolidation of the branch findings on LLM
    failure or unparseable output.
    """

    name = "synthesizer"
    findings_key = "findings"  # not used; synthesizer writes synthesis_output

    def __init__(
        self,
        llm: BaseLanguageModel | None = None,
        llm_config=None,
    ) -> None:
        """Initialize the synthesizer.

        Args:
            llm: Optional injected model (for tests/fakes).
            llm_config: Optional explicit config; otherwise from environment.
        """
        super().__init__(llm=llm, llm_config=llm_config)

    def build_user_prompt(self, state: ReviewState) -> str:
        """Build a prompt containing all branch findings for consolidation."""
        sections = []
        for key, label in (
            ("security_findings", "Security"),
            ("bug_findings", "Bug"),
            ("performance_findings", "Performance"),
        ):
            findings = state.get(key, []) or []
            if not findings:
                continue
            rendered = []
            for f in findings:
                if isinstance(f, dict):
                    rendered.append(
                        f"- [{f.get('severity')}] ({f.get('category')}) "
                        f"{f.get('file_path')}:{f.get('line_number')} — "
                        f"{f.get('title')} | {f.get('explanation')} | Fix: "
                        f"{f.get('remediation')}"
                    )
                else:
                    rendered.append(f"- {f}")
            sections.append(f"## {label} findings\n" + "\n".join(rendered))

        errors = state.get("errors", []) or []
        error_text = ("\n\n## Agent errors\n" + "\n".join(f"- {e}" for e in errors)) if errors else ""

        header = (
            f"Repository: {state.get('repo', 'unknown')}\n"
            f"Pull request: #{state.get('pr_number', '?')}\n\n"
            f"Consolidate the following findings into a final prioritized review.\n"
            f"Deduplicate and prioritize (Critical > High > Medium > Low). "
            f"Do not invent new issues.\n\n"
        )
        return header + "\n\n".join(sections) + error_text

    def _deterministic_fallback(self, state: ReviewState) -> dict[str, Any]:
        """Build a FinalReview-like dict from collected findings (no LLM)."""
        findings: list[Finding] = []
        seen: set[tuple] = set()
        for key in (
            "security_findings",
            "bug_findings",
            "performance_findings",
        ):
            for item in state.get(key, []) or []:
                if isinstance(item, dict):
                    try:
                        finding = Finding(
                            category=str(item.get("category") or "general"),
                            severity=normalize_severity(item.get("severity")),
                            file_path=_sanitize_path(item.get("file_path")),
                            line_number=_sanitize_line(item.get("line_number")),
                            title=str(item.get("title") or "Untitled finding")[:500],
                            explanation=str(item.get("explanation") or "")[:4000],
                            remediation=str(item.get("remediation") or "")[:4000],
                        )
                    except Exception:  # noqa: BLE001
                        continue
                elif isinstance(item, Finding):
                    finding = item
                else:
                    continue
                # Dedup on (category, file, line, title).
                dedupe_key = (
                    finding.category,
                    finding.file_path,
                    finding.line_number,
                    finding.title,
                )
                if dedupe_key in seen:
                    continue
                seen.add(dedupe_key)
                findings.append(finding)

        findings.sort(key=lambda f: priority_rank(f.severity))
        counts = {"Critical": 0, "High": 0, "Medium": 0, "Low": 0}
        for finding in findings:
            counts[finding.severity] = counts.get(finding.severity, 0) + 1

        output = {
            "repo": state.get("repo"),
            "pr_number": state.get("pr_number"),
            "commit_sha": state.get("commit_sha"),
            "summary": (
                "Deterministic consolidation (LLM summary unavailable). "
                f"{len(findings)} prioritized finding(s)."
            ),
            "prioritized_findings": [_finding_dict(f) for f in findings],
            "counts": counts,
            "coverage_notes": "Consolidated without LLM summarization; "
            "some agent outputs may have failed or been unparseable.",
            "fallback": True,
            "errors": list(state.get("errors", []) or []),
        }
        return {"synthesis_output": output, "current_agent": [self.name]}

    def run(self, state: ReviewState) -> dict[str, Any]:
        """Run the Final Reviewer with fallback to deterministic consolidation.

        Never raises for API/parse failures; on any failure it returns the
        deterministic fallback merged with the collected errors.
        """
        user_prompt = self.build_user_prompt(state)
        try:
            result = invoke_structured(
                self.llm,
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_prompt,
                schema=FinalReview,
            )
            review = _coerce_final_review(result)
            if review is not None:
                return {
                    "synthesis_output": _final_review_to_dict(review),
                    "current_agent": [self.name],
                }
            logger.warning("Final Reviewer returned unparseable output; using fallback")
        except Exception as exc:  # noqa: BLE001 - never crash the graph
            logger.error("Final Reviewer failed: %s", redact(exc))

        fallback = self._deterministic_fallback(state)
        # Preserve any errors recorded so far.
        fallback.setdefault("errors", [])
        return fallback


def _coerce_final_review(result: Any) -> FinalReview | None:
    """Accept a FinalReview, dict, or raw string and return a FinalReview."""
    from ..schemas import FinalReview

    content = getattr(result, "content", None)
    if content is not None and not isinstance(result, (FinalReview, dict)):
        result = content
    if isinstance(result, FinalReview):
        return result
    if isinstance(result, str):
        return parse_final_review(result)
    if isinstance(result, dict):
        raw = result.model_dump_json() if hasattr(result, "model_dump_json") else None
        if raw:
            return parse_final_review(raw)
        # Build from dict directly.
        findings_raw = result.get("prioritized_findings", result.get("findings"))
        if not isinstance(findings_raw, list):
            return None
        findings: list[PrioritizedFinding] = []
        for item in findings_raw:
            if not isinstance(item, dict):
                continue
            try:
                findings.append(
                    PrioritizedFinding(
                        category=str(item.get("category") or "general"),
                        severity=normalize_severity(item.get("severity")),
                        file_path=_sanitize_path(item.get("file_path")),
                        line_number=_sanitize_line(item.get("line_number")),
                        title=str(item.get("title") or "Untitled finding")[:500],
                        explanation=str(item.get("explanation") or "")[:4000],
                        remediation=str(item.get("remediation") or "")[:4000],
                    )
                )
            except Exception:  # noqa: BLE001
                continue
        findings.sort(key=lambda f: priority_rank(f.severity))
        counts = {"Critical": 0, "High": 0, "Medium": 0, "Low": 0}
        for f in findings:
            counts[f.severity] = counts.get(f.severity, 0) + 1
        return FinalReview(
            summary=str(result.get("summary") or "No summary provided.")[:4000],
            prioritized_findings=findings,
            counts=counts,
            coverage_notes=result.get("coverage_notes")
            if isinstance(result.get("coverage_notes"), str)
            else None,
        )
    return None


def _final_review_to_dict(review: FinalReview) -> dict[str, Any]:
    """Serialize a FinalReview into a JSON-safe dict for the state."""
    return {
        "summary": review.summary,
        "prioritized_findings": [_finding_dict(f) for f in review.prioritized_findings],
        "counts": review.counts,
        "coverage_notes": review.coverage_notes,
        "fallback": False,
    }


def _finding_dict(finding: Finding | PrioritizedFinding) -> dict[str, Any]:
    """Convert a finding model into a plain dict for the state."""
    return {
        "agent": getattr(finding, "agent", "synthesizer"),
        "category": finding.category,
        "severity": finding.severity,
        "file_path": finding.file_path,
        "line_number": finding.line_number,
        "title": finding.title,
        "explanation": finding.explanation,
        "remediation": finding.remediation,
    }
