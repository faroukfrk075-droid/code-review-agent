"""Abstract base agent and shared LLM/parser utilities.

Centralizes:
  * the LangGraph node contract (`run(state)` returns a partial state dict),
  * a single, defensive path for invoking the LLM and parsing structured
    output, with a JSON fallback for malformed model responses,
  * redaction of API keys / tokens before any text is logged or stored,
  * normalization of severity and line numbers (never fabricated).

Subclasses supply a system prompt and their specific finding schema; the
shared machinery handles parsing, error capture, and state merging.
"""

from __future__ import annotations

import json
import logging
import re
from abc import ABC, abstractmethod
from typing import Any, Iterable

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.language_models import BaseLanguageModel

from ..config import LLMConfig, build_llm
from ..schemas import Finding, FindingReport, normalize_severity, priority_rank
from ..state import ReviewState

logger = logging.getLogger(__name__)

# Secret patterns that must never leak into logs, state, or errors.
_SECRET_PATTERNS = [
    re.compile(r"\bsk-[A-Za-z0-9_\-]{10,}\b"),  # DeepSeek / OpenAI style keys
    re.compile(r"\bnvapi-[A-Za-z0-9_\-]{10,}\b"),  # NVIDIA API keys
    re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),  # GitHub classic PATs
    re.compile(r"\bghs_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
]


def redact(text: object, limit: int = 2000) -> str:
    """Redact secrets and truncate text for safe logging/state."""
    s = "" if text is None else str(text)
    for pattern in _SECRET_PATTERNS:
        s = pattern.sub("<redacted>", s)
    if len(s) > limit:
        s = s[:limit] + "…(truncated)"
    return s


# ---------------------------------------------------------------------------
# Parsing / fallback helpers
# ---------------------------------------------------------------------------

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


def _extract_json_candidates(raw: str) -> Iterable[str]:
    """Yield candidate JSON substrings from a raw model response."""
    stripped = raw.strip()
    if stripped:
        yield stripped
    for match in _JSON_FENCE_RE.finditer(raw):
        yield match.group(1)
    # Find the outermost {...} / [...] slice as a last resort.
    for opener, closer in (("{", "}"), ("[", "]")):
        start = raw.find(opener)
        end = raw.rfind(closer)
        if start != -1 and end > start:
            yield raw[start : end + 1]


def _repair_json(text: str) -> str | None:
    """Lightweight repair for common JSON malformations (trailing commas etc.)."""
    fixed = re.sub(r",\s*([}\]])", r"\1", text)
    fixed = re.sub(r"\s+", " ", fixed)
    if fixed != text:
        return fixed
    return None


def parse_findings_report(raw: str, agent: str) -> FindingReport:
    """Parse a raw model response into a FindingReport defensively.

    Strategy (in order): exact JSON -> fenced JSON -> outermost slice ->
    repaired JSON -> empty report. On total failure, an empty report is
    returned; callers record an error in the state.
    """
    candidates = list(_extract_json_candidates(raw))
    data: object = None
    for candidate in candidates:
        for attempt in (candidate, _repair_json(candidate) or candidate):
            try:
                data = json.loads(attempt)
                break
            except (json.JSONDecodeError, TypeError):
                continue
        if data is not None:
            break

    report = FindingReport(agent=agent, findings=[])
    if not isinstance(data, dict):
        return report

    findings_raw = data.get("findings")
    if not isinstance(findings_raw, list):
        return report

    for item in findings_raw:
        if not isinstance(item, dict):
            continue
        try:
            finding = Finding(
                category=str(item.get("category") or agent),
                severity=normalize_severity(item.get("severity")),
                file_path=_sanitize_path(item.get("file_path")),
                line_number=_sanitize_line(item.get("line_number")),
                title=str(item.get("title") or "Untitled finding")[:500],
                explanation=str(item.get("explanation") or "")[:4000],
                remediation=str(item.get("remediation") or "")[:4000],
            )
            report.findings.append(finding)
        except Exception:  # noqa: BLE001 - defensive; skip malformed items
            logger.warning("Skipping malformed finding item from %s", agent)
    return report


def _sanitize_path(value: object) -> str | None:
    """Sanitize a file path from the model; drop absolute/odd values."""
    if not isinstance(value, str) or not value.strip():
        return None
    path = value.strip()
    # Reject absolute paths and parent traversal.
    if path.startswith("/") or path.startswith("~") or ".." in path:
        return None
    return path[:500]


def _sanitize_line(value: object) -> int | None:
    """Return a safe non-negative integer line number, else None.

    Never fabricates a line: anything non-numeric or negative becomes None.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, float) and value.is_integer():
        return int(value) if value > 0 else None
    if isinstance(value, str):
        text = value.strip()
        if re.fullmatch(r"\d+", text):
            n = int(text)
            return n if n > 0 else None
        # Allow "12" embedded in prose like "line 12" only if unambiguous.
        match = re.fullmatch(r"(?:line\s+)?(\d+)", text.lower())
        if match:
            n = int(match.group(1))
            return n if n > 0 else None
    return None


def parse_final_review(raw: str) -> FinalReview | None:
    """Parse a raw response into a FinalReview, or None if unparseable."""
    from ..schemas import FinalReview, PrioritizedFinding  # local import to avoid cycles

    data: object = None
    for candidate in _extract_json_candidates(raw):
        for attempt in (candidate, _repair_json(candidate) or candidate):
            try:
                data = json.loads(attempt)
                break
            except (json.JSONDecodeError, TypeError):
                continue
        if data is not None:
            break
    if not isinstance(data, dict):
        return None

    findings_raw = data.get("prioritized_findings", data.get("findings"))
    if not isinstance(findings_raw, list):
        return None

    findings: list[PrioritizedFinding] = []
    for item in findings_raw:
        if not isinstance(item, dict):
            continue
        try:
            finding = PrioritizedFinding(
                category=str(item.get("category") or "general"),
                severity=normalize_severity(item.get("severity")),
                file_path=_sanitize_path(item.get("file_path")),
                line_number=_sanitize_line(item.get("line_number")),
                title=str(item.get("title") or "Untitled finding")[:500],
                explanation=str(item.get("explanation") or "")[:4000],
                remediation=str(item.get("remediation") or "")[:4000],
            )
            findings.append(finding)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Skipping malformed prioritized finding: %s", redact(exc))

    findings.sort(key=lambda f: priority_rank(f.severity))
    counts = {"Critical": 0, "High": 0, "Medium": 0, "Low": 0}
    for finding in findings:
        counts[finding.severity] = counts.get(finding.severity, 0) + 1

    return FinalReview(
        summary=str(data.get("summary") or "No summary provided.")[:4000],
        prioritized_findings=findings,
        counts=counts,
        coverage_notes=data.get("coverage_notes")
        if isinstance(data.get("coverage_notes"), str)
        else None,
    )


# ---------------------------------------------------------------------------
# Shared LLM invocation
# ---------------------------------------------------------------------------

#: Default structured-output steering method for ChatOpenAI/OpenRouter.
#: Accepts "function_calling", "json_schema", or "json_mode".
DEFAULT_STRUCTURED_METHOD = "function_calling"


def invoke_structured(
    llm: BaseLanguageModel,
    system_prompt: str,
    user_prompt: str,
    schema: type,
    method: str | None = None,
) -> Any:
    """Invoke an LLM with structured-output support, falling back to text.

    The steering method (``"function_calling"``, ``"json_schema"``, or
    ``"json_mode"``) is configurable and passed straight through to
    ``with_structured_output``. If the model/provider does not support it,
    fall back to a plain text invocation and parse defensively.

    Args:
        llm: Language model instance.
        system_prompt: System message content.
        user_prompt: User message content.
        schema: Pydantic model (or schema) to enforce.
        method: Steering method for ``with_structured_output``. Defaults to
            ``"function_calling"`` (unchanged prior behavior).

    Returns:
        Parsed structured output, a raw string, or a message content,
        depending on the model's response.
    """
    method = method or DEFAULT_STRUCTURED_METHOD
    structured = None
    if hasattr(llm, "with_structured_output"):
        try:
            structured = llm.with_structured_output(schema, method=method)
        except Exception:  # noqa: BLE001 - fall through to text path
            logger.warning(
                "Structured output failed with method=%r; retrying default",
                method,
            )
            try:
                structured = llm.with_structured_output(schema)
            except Exception:  # noqa: BLE001
                structured = None

    if structured is not None:
        try:
            return structured.invoke(
                [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
            )
        except Exception:  # noqa: BLE001 - fall through to text path
            logger.warning("Structured output invocation failed; falling back to text")

    response = llm.invoke([SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)])
    return getattr(response, "content", str(response))


def run_llm_agent(
    llm: BaseLanguageModel,
    *,
    agent: str,
    system_prompt: str,
    user_prompt: str,
    schema: type,
    state: ReviewState,
    findings_key: str,
    method: str | None = None,
) -> dict[str, Any]:
    """Execute an LLM-backed agent and merge a partial state update.

    Returns a dict with at most the target findings key (reducer-appended),
    plus `current_agent` and any `errors`. Never raises for API/parse
    failures; instead it appends to `errors` and returns empty findings.
    """
    try:
        result = invoke_structured(
            llm, system_prompt, user_prompt, schema, method=method
        )
        report = _coerce_to_report(result, agent)
        findings = [_finding_to_dict(f, agent) for f in report.findings]
        update: dict[str, Any] = {
            findings_key: findings,
            "findings": findings,
            "current_agent": [agent],
        }
        if not findings:
            # Not an error by itself; an agent may legitimately find nothing.
            update["current_agent"] = [agent]
        return update
    except Exception as exc:  # noqa: BLE001 - never crash the graph
        message = redact(f"{agent} agent failed: {exc}")
        logger.error(message)
        return {"errors": [message], "current_agent": [agent]}


def _coerce_to_report(result: Any, agent: str) -> FindingReport:
    """Accept a FindingReport, a dict, or a raw string and normalize it."""
    content = getattr(result, "content", None)
    if content is not None and not isinstance(result, (FindingReport, Finding, dict)):
        result = content
    if isinstance(result, FindingReport):
        return result
    if isinstance(result, Finding):
        return FindingReport(agent=agent, findings=[result])
    if isinstance(result, dict):
        findings = result.get("findings", [])
        if isinstance(findings, list):
            parsed = []
            for item in findings:
                if isinstance(item, dict):
                    try:
                        parsed.append(
                            Finding(
                                category=str(item.get("category") or agent),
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
            return FindingReport(agent=agent, findings=parsed)
        # dict may itself be the raw string wrapper; ignore
        return FindingReport(agent=agent, findings=[])
    if isinstance(result, str):
        return parse_findings_report(result, agent)
    return FindingReport(agent=agent, findings=[])


def _finding_to_dict(finding: Finding, agent: str) -> dict[str, Any]:
    """Convert a validated Finding into a plain dict for the state."""
    return {
        "agent": agent,
        "category": finding.category,
        "severity": finding.severity,
        "file_path": finding.file_path,
        "line_number": finding.line_number,
        "title": finding.title,
        "explanation": finding.explanation,
        "remediation": finding.remediation,
    }


class BaseAgent(ABC):
    """Abstract base for specialized review agents.

    Subclasses define `name`, `system_prompt`, `findings_key`, and implement
    `build_user_prompt(state)`. `run` invokes the LLM via the shared
    defensive path and returns a partial state update.
    """

    name: str = "base"
    findings_key: str = "findings"
    system_prompt: str = ""
    #: Structured-output steering method for with_structured_output.
    #: Overridable per-subclass and/or via env LLM_STRUCTURED_METHOD.
    structured_output_method: str = DEFAULT_STRUCTURED_METHOD

    def _effective_method(self) -> str:
        """Return the configured method, falling back to env/default."""
        import os

        method = (os.getenv("LLM_STRUCTURED_METHOD") or "").strip()
        if method:
            return method
        if self._llm_config is not None and self._llm_config.structured_method:
            return self._llm_config.structured_method
        if self.structured_output_method:
            return self.structured_output_method
        return DEFAULT_STRUCTURED_METHOD

    def __init__(
        self,
        llm: BaseLanguageModel | None = None,
        llm_config: LLMConfig | None = None,
        llm_factory=None,
    ) -> None:
        """Initialize, lazily constructing the configured LLM.

        Args:
            llm: Optional injected model (for tests/fakes).
            llm_config: Optional explicit config; otherwise from environment.
            llm_factory: Optional callable returning a model (used by the
                graph to share an injected model across agents). Takes
                precedence over `llm`.
        """
        self._llm = llm
        self._llm_config = llm_config
        self._llm_factory = llm_factory
        self._llm_holder: BaseLanguageModel | None = llm

    @property
    def llm(self) -> BaseLanguageModel:
        """Return the LLM, constructing it on first use."""
        if self._llm_holder is None:
            if self._llm_factory is not None:
                self._llm_holder = self._llm_factory(self._llm_config)
            else:
                self._llm_holder = build_llm(self._llm_config)
        return self._llm_holder

    def build_user_prompt(self, state: ReviewState) -> str:
        """Build the user prompt from the review state (diff and metadata)."""
        diff = state.get("diff_text", "")
        repo = state.get("repo", "unknown")
        pr_number = state.get("pr_number", "?")
        return (
            f"Repository: {repo}\nPull request: #{pr_number}\n\n"
            f"Review the following unified diff for {self.name} issues.\n"
            f"Only report issues that are evidenced in this diff. "
            f"Do not invent file paths or line numbers; set them to null when "
            f"not evidenced. Return a single JSON object:\n"
            f'{{"findings": [{{"category": "...", "severity": "Critical|High|Medium|Low", '
            f'"file_path": "...", "line_number": N, "title": "...", '
            f'"explanation": "...", "remediation": "..."}}]}}\n\n'
            f"DIFF:\n{diff}"
        )

    @abstractmethod
    def run(self, state: ReviewState) -> dict[str, Any]:
        """Execute the agent and return a partial state update."""
        raise NotImplementedError

    def _llm_run(
        self, state: ReviewState, schema: type, method: str | None = None
    ) -> dict[str, Any]:
        """Run the configured LLM agent with the shared defensive pipeline.

        Args:
            state: Current ReviewState.
            schema: Pydantic schema to enforce.
            method: Structured-output steering method; defaults to
                ``"function_calling"``.
        """
        user_prompt = self.build_user_prompt(state)
        return run_llm_agent(
            self.llm,
            agent=self.name,
            system_prompt=self.system_prompt,
            user_prompt=user_prompt,
            schema=schema,
            state=state,
            findings_key=self.findings_key,
            method=method or self._effective_method(),
        )
