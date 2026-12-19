"""Bug detection agent (LLM-backed, structured output).

Identifies logical errors, potential crashes, unhandled exceptions, edge
cases, and incorrect behavior. This replaces the former Style/Architecture
stub: the style/architecture slot is taken by Bug Detection, and structural
concerns are handled by the Final Reviewer (which does not invent new issues).
Findings use a Pydantic `FindingReport` with a defensive parser/fallback.
"""

from __future__ import annotations

from typing import Any

from langchain_core.language_models import BaseLanguageModel

from ..schemas import FindingReport
from ..state import ReviewState
from .base import BaseAgent

SYSTEM_PROMPT = """You are a senior bug-detection code reviewer for a pull request.

Analyze the provided unified diff and report ONLY logic/behavior bugs that are
clearly evidenced in the diff. Focus on:
- Logical errors (incorrect conditions, off-by-one, inverted booleans, wrong operators)
- Potential crashes: unhandled exceptions, None/null dereferences, missing
  attribute/index, unsafe type assumptions
- Edge cases (empty input, zero/negative values, boundaries, unicode, concurrency)
- Incorrect control flow, error handling that swallows or mishandles failures,
  and incorrect return values

Rules:
- Every finding must cite the specific file and (when evident) line in the diff.
  If you cannot evidence a location, set file_path and/or line_number to null.
  NEVER invent line numbers or file paths.
- Provide a concise, evidence-backed explanation (including the failing scenario
  where possible) and a concrete remediation.
- Severity must be exactly one of: Critical, High, Medium, Low.
- Return ONLY a JSON object matching:
  {"findings": [{"category": "...", "severity": "Critical|High|Medium|Low",
   "file_path": "...", "line_number": N, "title": "...",
   "explanation": "...", "remediation": "..."}]}
- If you find no issues, return {"findings": []}.
- Do not include any commentary outside the JSON object.
"""


class BugAgent(BaseAgent):
    """Bug-detection LLM review agent.

    Uses the configured DeepSeek model with structured output (FindingReport)
    and a defensive JSON fallback. Writes to `bug_findings`.
    """

    name = "bug"
    findings_key = "bug_findings"
    system_prompt = SYSTEM_PROMPT

    def __init__(
        self,
        llm: BaseLanguageModel | None = None,
        llm_config=None,
    ) -> None:
        """Initialize the bug detection agent.

        Args:
            llm: Optional injected model (for tests/fakes).
            llm_config: Optional explicit config; otherwise from environment.
        """
        super().__init__(llm=llm, llm_config=llm_config)

    def run(self, state: ReviewState) -> dict[str, Any]:
        """Run the bug detection review and return a partial state update.

        Returns a dict with `bug_findings` (reducer-appended),
        `current_agent`, and any `errors`. Never raises for API/parse
        failures.
        """
        return self._llm_run(state, schema=FindingReport)
