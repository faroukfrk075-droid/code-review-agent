"""Performance review agent (LLM-backed, structured output).

Detects inefficient algorithms, N+1 queries, blocking I/O in async paths,
memory issues, and other bottlenecks. Findings are produced via a Pydantic
`FindingReport` schema with a defensive parser/fallback and captured errors.
"""

from __future__ import annotations

from typing import Any

from langchain_core.language_models import BaseLanguageModel

from ..schemas import FindingReport
from ..state import ReviewState
from .base import BaseAgent

SYSTEM_PROMPT = """You are a senior performance code reviewer for a pull request.

Analyze the provided unified diff and report ONLY performance-relevant issues
that are clearly evidenced in the diff. Focus on:
- Inefficient algorithms or data structures (quadratic loops, unnecessary work)
- N+1 database or API queries; missing batching/limiting
- Blocking operations (synchronous I/O, sleep, locks) in latency-sensitive or
  async/concurrent paths
- Memory growth, unnecessary copies, or unbounded collections
- Hot-path costs that scale badly with input size

Rules:
- Every finding must cite the specific file and (when evident) line in the diff.
  If you cannot evidence a location, set file_path and/or line_number to null.
  NEVER invent line numbers or file paths.
- Provide a concise, evidence-backed explanation and a concrete remediation
  with expected impact where reasonable.
- Severity must be exactly one of: Critical, High, Medium, Low.
- Return ONLY a JSON object matching:
  {"findings": [{"category": "...", "severity": "Critical|High|Medium|Low",
   "file_path": "...", "line_number": N, "title": "...",
   "explanation": "...", "remediation": "..."}]}
- If you find no issues, return {"findings": []}.
- Do not include any commentary outside the JSON object.
"""


class PerformanceAgent(BaseAgent):
    """Performance-focused LLM review agent.

    Uses the configured DeepSeek model with structured output (FindingReport)
    and a defensive JSON fallback. Writes to `performance_findings`.
    """

    name = "performance"
    findings_key = "performance_findings"
    system_prompt = SYSTEM_PROMPT

    def __init__(
        self,
        llm: BaseLanguageModel | None = None,
        llm_config=None,
    ) -> None:
        """Initialize the performance agent.

        Args:
            llm: Optional injected model (for tests/fakes).
            llm_config: Optional explicit config; otherwise from environment.
        """
        super().__init__(llm=llm, llm_config=llm_config)

    def run(self, state: ReviewState) -> dict[str, Any]:
        """Run the performance review and return a partial state update.

        Returns a dict with `performance_findings` (reducer-appended),
        `current_agent`, and any `errors`. Never raises for API/parse
        failures.
        """
        return self._llm_run(state, schema=FindingReport)
