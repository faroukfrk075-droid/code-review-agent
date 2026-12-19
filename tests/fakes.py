"""Offline fakes for LLM-backed agents (no network, no API keys).

These are LangChain-compatible stand-ins: objects with `invoke` (and
`with_structured_output`) that return canned content. They let tests exercise
the full graph deterministically, including failure modes (malformed JSON,
API errors).
"""

from __future__ import annotations

import json
from typing import Any, Sequence

from langchain_core.messages import BaseMessage


class _FakeAIMessage(BaseMessage):
    """Minimal message carrying a string content.

    ``type`` is required by ``langchain_core.messages.BaseMessage``
    (it's the message-type discriminator), so it must be provided.
    """

    content: Any
    type: str = "ai"


class FakeLLM:
    """A fake chat model that returns queued responses.

    Each call pops the next response. If a callable is queued, it is invoked
    with the messages; otherwise the value is used as content (string or
    object). When the queue is exhausted, the last response is reused.
    """

    def __init__(self, responses: Sequence[Any] | None = None) -> None:
        self._responses: list[Any] = list(responses or [])
        self._index = 0
        self.calls: list[list[BaseMessage]] = []

    def invoke(self, messages: Sequence[BaseMessage]) -> _FakeAIMessage:
        self.calls.append(list(messages))
        if not self._responses:
            return _FakeAIMessage(content="{\"findings\": []}")
        idx = min(self._index, len(self._responses) - 1)
        self._index += 1
        resp = self._responses[idx]
        if callable(resp):
            return _FakeAIMessage(content=resp(messages))
        return _FakeAIMessage(content=resp)

    def with_structured_output(self, schema: type) -> "FakeLLM":
        """Return self; the fake returns whatever the queue provides, and the
        agent layer coerces it (dict/FindingReport/string) defensively.
        """
        return self


def make_report_json(findings: list[dict]) -> str:
    """Serialize a findings list into the expected JSON object shape."""
    return json.dumps({"findings": findings})


def make_final_json(
    summary: str, findings: list[dict], coverage_notes: str | None = None
) -> str:
    """Serialize a final review into the expected JSON object shape."""
    obj: dict[str, Any] = {
        "summary": summary,
        "prioritized_findings": findings,
    }
    if coverage_notes is not None:
        obj["coverage_notes"] = coverage_notes
    return json.dumps(obj)
