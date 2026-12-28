"""Opt-in full-graph live smoke script.

Never imported by pytest, never printing API keys, not touching
FINAL_REPORT.md, .env, src/config.py, or src/fallback.py.

Usage (opt-in, requires LLM key + network):
    LLM_PROVIDER=openrouter LLM_MODEL=openrouter/free python -m scripts.smoke_graph_live
"""
from __future__ import annotations

import time
import sys
import traceback

from src.graph import build_graph
from src.state import empty_state
from tests.fakes import MINI_DIFF, FakeLLM, make_report_json, make_final_json

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MINI_DIFF = (
    "diff --git a/app.py b/app.py\n"
    "--- a/app.py\n"
    "+++ b/app.py\n"
    "@@ -1,3 +1,4 @@\n"
    " import os\n"
    "-print(1)\n"
    "+print(2)\n"
    "+print(3)\n"
)

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    # Build the graph (no LLM key needed for compilation; real LLM use
    # requires the appropriate key / env var for the chosen provider).
    graph = build_graph()

    # Local-diff mode: ingest_diff_node sees "diff" in state and never
    # touches DiffFetcher / GitHub API.
    state = empty_state(repo="owner/repo", pr_number=1, commit_sha="abc123", diff=MINI_DIFF)

    try:
        t0 = time.perf_counter()
        result = graph.invoke(state)
        elapsed = time.perf_counter() - t0
    except Exception as exc:  # noqa: BLE001 - capture any crash
        print(f"graph crashed after {elapsed:.3f}s: {exc}")
        traceback.print_exc()
        sys.exit(1)

    # ---- Extract / summarise results ---------------------------------------
    sf = len(result.get("security_findings", []))
    bf = len(result.get("bug_findings", []))
    pf = len(result.get("performance_findings", []))
    all_f = len(result.get("findings", []))

    # Quick duplicate check: count unique (file_path, line_number, title) tuples
    unique_keys = set()
    for finding_list in (result.get("security_findings", []),
                         result.get("bug_findings", []),
                         result.get("performance_findings", [])):
        for f in finding_list:
            if isinstance(f, dict):
                key = (f.get("file_path"), f.get("line_number"), f.get("title"))
                unique_keys.add(key)
    dupes = all_f - len(unique_keys)

    errors = result.get("errors", []) or []
    # Provider / fallback metadata, if any (populated by the agents'
    # structured-output wrappers).
    provider_meta = result.get("synthesis_output", {})

    # Compact synthesis summary
    synth_summary = ""
    if isinstance(provider_meta, dict):
        synth_summary = provider_meta.get("summary", "")
        if not synth_summary:
            synth_summary = str(provider_meta)[:200]

    # ---- Print ------------------------------------------------------------
    print(f"elapsed: {elapsed:.3f}s")
    print(f"security_findings: {sf}")
    print(f"bug_findings:      {bf}")
    print(f"performance_findings: {pf}")
    print(f"findings (total):  {all_f}")
    print(f"duplicates removed: {dupes}")
    print(f"errors: {errors}")
    print(f"synthesis_output.summary: {synth_summary}")


if __name__ == "__main__":
    main()