"""Standalone benchmark: structured-output methods on a code-review diff.

NOT run live unless you set OPENROUTER_API_KEY and explicitly want a live
call. This script uses src.config.get_llm() and exercises the three
`with_structured_output` steering methods (json_schema, function_calling,
json_mode) on a 15-line Python diff containing:

  * a SQL-injection vulnerability (string concatenation into a query)
  * an unguarded `rows[0]` IndexError

Prints a summary table: method, run index, status, latency (s), findings
count, schema-valid (Pydantic parse), error.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import get_llm  # noqa: E402
from src.schemas import Finding, FindingReport  # noqa: E402

# 15-line diff with two clear issues.
DIFF = """diff --git a/app/db.py b/app/db.py
--- a/app/db.py
+++ b/app/db.py
@@ -1,8 +1,10 @@
 import sqlite3

 def fetch(user_id: str):
     conn = sqlite3.connect("app.db")
-    row = conn.execute("SELECT * FROM users WHERE id = " + user_id).fetchone()
+    row = conn.execute(
+        "SELECT * FROM users WHERE id = ?", (user_id,)
+    ).fetchone()
     rows = [row]
     return rows[0]
"""

SYSTEM_PROMPT = """You are a senior security code reviewer.
Report ONLY security-relevant issues evidenced in the diff.
Focus on SQL injection, secrets, authn/authz, unsafe deserialization.
Every finding must cite file_path and line_number (null if not evidenced).
Severity one of: Critical, High, Medium, Low.
Return ONLY JSON: {"findings": [{...}]}.
Do not invent line numbers or file paths.
"""


def _expected_issues() -> set[str]:
    return {"sqli", "indexerror"}


def _summarize(report: Any) -> dict[str, Any]:
    findings = getattr(report, "findings", [])
    titles = {f.title.lower().replace(" ", "-") for f in findings}
    return {
        "count": len(findings),
        "titles": titles,
        "schema_valid": isinstance(report, FindingReport),
    }


def run_once(llm: Any, method: str, run: int) -> dict[str, Any]:
    """Run one structured-output invocation; return result summary."""
    start = time.monotonic()
    status = "ok"
    error = ""
    findings_count = 0
    schema_valid = False
    try:
        structured = llm.with_structured_output(FindingReport, method=method)
        result = structured.invoke(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "DIFF:\n" + DIFF},
            ]
        )
        elapsed = time.monotonic() - start
        summary = _summarize(result)
        findings_count = summary["count"]
        schema_valid = summary["schema_valid"]
    except Exception as exc:  # noqa: BLE001
        elapsed = time.monotonic() - start
        status = "error"
        error = type(exc).__name__ + ": " + str(exc)[:200]
    return {
        "method": method,
        "run": run,
        "status": status,
        "latency": round(elapsed, 3),
        "findings": findings_count,
        "schema_valid": schema_valid,
        "error": error,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs", type=int, default=3, help="Runs per method (default 3)."
    )
    parser.add_argument(
        "--no-live",
        action="store_true",
        default=False,
        help="Do not call the live LLM; just validate the script compiles.",
    )
    args = parser.parse_args()

    if args.no_live:
        print("Dry-run mode: script compiles and imports cleanly. No live call.")
        try:
            llm = get_llm()
            print("get_llm() OK:", type(llm).__name__)
        except ValueError as exc:
            print("get_llm() raised (expected without key):", str(exc)[:120])
        return 0

    llm = get_llm()
    methods = ["json_schema", "function_calling", "json_mode"]
    rows: list[dict[str, Any]] = []
    for method in methods:
        for run in range(1, args.runs + 1):
            rows.append(run_once(llm, method, run))

    print("\nStructured-output benchmark (OpenRouter via ChatOpenAI)")
    print("=" * 78)
    print(
        f"{'method':<16} {'run':<4} {'status':<8} {'latency(s)':<12} "
        f"{'findings':<9} {'schema_valid':<12} error"
    )
    print("-" * 78)
    for row in rows:
        print(
            f"{row['method']:<16} {row['run']:<4} {row['status']:<8} "
            f"{row['latency']:<12} {row['findings']:<9} "
            f"{str(row['schema_valid']):<12} {row['error']}"
        )
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
