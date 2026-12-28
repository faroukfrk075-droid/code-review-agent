"""Manual, opt-in NVIDIA NIM diagnostics.

Run explicitly:
    python -m tests.manual_nvidia_review_check

This module is not collected as an ordinary pytest test.
"""

from __future__ import annotations

import json
import os
import re

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from openai import OpenAI
from pydantic import BaseModel

load_dotenv()

NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
NVIDIA_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"


class MinimalFinding(BaseModel):
    issue: str


_SENSITIVE_PATTERNS = [
    (re.compile(r"\bnvapi-[A-Za-z0-9_-]+"), "<redacted-key>"),
    (re.compile(r"(Function ['\"])[^'\"]+(['\"])", re.I), r"\1<redacted-function-id>\2"),
    (re.compile(r"(account ['\"])[^'\"]+(['\"])", re.I), r"\1<redacted-account-id>\2"),
]


def sanitize(value: object) -> str:
    text = "" if value is None else str(value)
    for pattern, replacement in _SENSITIVE_PATTERNS:
        text = pattern.sub(replacement, text)
    return text[:1000]


def get_error_info(exc: BaseException) -> tuple[str | None, str]:
    status = getattr(exc, "status_code", None)
    response = getattr(exc, "response", None)
    body = getattr(response, "text", None)

    if body:
        try:
            payload = json.loads(body)
            if isinstance(payload, dict):
                title = payload.get("title")
                detail = payload.get("detail")
                return str(status) if status is not None else None, sanitize(
                    f"{title}: {detail}" if title or detail else payload
                )
        except (json.JSONDecodeError, TypeError):
            pass
    body_text = sanitize(body) if body else sanitize(exc)
    return str(status) if status is not None else None, body_text


def report(name: str, action):
    print(f"\nTest: {name}")
    print("Provider: nvidia")
    print(f"Model: {NVIDIA_MODEL}")
    try:
        action()
        print("HTTP status: success")
        print("Failure stage: inference completed")
    except Exception as exc:
        status, details = get_error_info(exc)
        print(f"HTTP status: {status or 'not provided'}")
        print(f"Sanitized error details: {details or type(exc).__name__}")
        if status:
            print("Failure stage: provider request rejected before/during inference")
        else:
            print("Failure stage: local/network or unknown")


def main() -> int:
    api_key = (os.getenv("NVIDIA_API_KEY") or "").strip()
    if not api_key:
        print("NVIDIA_API_KEY is not set.")
        return 2

    llm = ChatOpenAI(
        base_url=NVIDIA_BASE_URL,
        api_key=api_key,
        model=NVIDIA_MODEL,
        temperature=0,
        timeout=60,
        max_retries=0,
    )

    def plain_langchain():
        response = llm.invoke("Reply with exactly: NVIDIA OK")
        print(f"Response: {sanitize(getattr(response, 'content', response))}")

    def structured():
        structured_llm = llm.with_structured_output(
            MinimalFinding,
            method="function_calling",
        )
        result = structured_llm.invoke("Return one issue: a hardcoded API key.")
        print(f"Response: {sanitize(result.model_dump_json())}")

    def json_mode():
        structured_llm = llm.with_structured_output(
            MinimalFinding,
            method="json_mode",
        )
        result = structured_llm.invoke("Return one issue: a hardcoded API key.")
        print(f"Response: {sanitize(result.model_dump_json())}")

    def direct_openai():
        client = OpenAI(
            base_url=NVIDIA_BASE_URL,
            api_key=api_key,
            timeout=60,
            max_retries=0,
        )
        response = client.chat.completions.create(
            model=NVIDIA_MODEL,
            messages=[{"role": "user", "content": "Reply with exactly: NVIDIA OK"}],
        )
        print(f"Response: {sanitize(response.choices[0].message.content)}")

    report("A - Plain text (LangChain ChatOpenAI)", plain_langchain)
    report("B - Structured function_calling", structured)
    report("C - Structured json_mode", json_mode)
    report("D - Direct OpenAI-compatible plain text", direct_openai)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
