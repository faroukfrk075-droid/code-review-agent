"""Security review agent (LLM-backed, structured output).

Detects vulnerabilities and insecure practices: injection, secrets,
authentication/authorization issues, unsafe deserialization, etc. Findings
are produced via a Pydantic `FindingReport` schema with a defensive parser
and fallback, and every failure is captured in state `errors` rather than
crashing the graph.
"""

from __future__ import annotations

from typing import Any

from langchain_core.language_models import BaseLanguageModel

from ..schemas import FindingReport
from ..state import ReviewState
from .base import BaseAgent

SYSTEM_PROMPT = """You are a senior security code reviewer for a pull request.

Analyze the provided unified diff and report ONLY security-relevant issues that
are clearly evidenced in the diff. Focus on:
- Injection risks (SQL, command, path, LDAP, template, etc.)
- Hardcoded or leaked secrets and credentials
- Broken authentication/authorization (missing checks, privilege issues)
- Unsafe deserialization (e.g. pickle, yaml.load without SafeLoader)
- Insecure cryptography, weak randomness, or unsafe defaults
- Sensitive data exposure in logs or responses

Rules:
- Every finding must cite the specific file and (when evident) line in the diff.
  If you cannot evidence a location, set file_path and/or line_number to null.
  NEVER invent line numbers or file paths.
- Provide a concise, evidence-backed explanation and a concrete remediation.
- Severity must be exactly one of: Critical, High, Medium, Low.
- Return ONLY a JSON object matching:
  {"findings": [{"category": "...", "severity": "Critical|High|Medium|Low",
   "file_path": "...", "line_number": N, "title": "...",
   "explanation": "...", "remediation": "..."}]}
- If you find no issues, return {"findings": []}.
- Do not include any commentary outside the JSON object.
"""


class SecurityAgent(BaseAgent):
    """Security-focused LLM review agent.

    Uses the configured DeepSeek model with structured output (FindingReport)
    and a defensive JSON fallback. Writes to `security_findings`.
    """

    name = "security"
    findings_key = "security_findings"
    system_prompt = SYSTEM_PROMPT

    def __init__(
        self,
        llm: BaseLanguageModel | None = None,
        llm_config=None,
    ) -> None:
        """Initialize the security agent.

        Args:
            llm: Optional injected model (for tests/fakes).
            llm_config: Optional explicit config; otherwise from environment.
        """
        super().__init__(llm=llm, llm_config=llm_config)

    def run(self, state: ReviewState) -> dict[str, Any]:
        """Run the security review and return a partial state update.

        Returns a dict with `security_findings` (reducer-appended),
        `current_agent`, and any `errors`. Never raises for API/parse
        failures.
        """
        return self._llm_run(state, schema=FindingReport)
