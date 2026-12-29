"""Opt-in full-graph live smoke script.

Never imported by pytest, never printing API keys, not touching
FINAL_REPORT.md, .env, src/config.py, or src/fallback.py.

Usage (opt-in, requires LLM key + network):
    LLM_PROVIDER=nvidia LLM_MODEL= LLM_FALLBACK_PROVIDER=openrouter python -m scripts.smoke_graph_live
"""
from __future__ import annotations

import os
import time
import sys
import traceback

from src.graph import build_graph
from src.state import empty_state

# ---------------------------------------------------------------------------
# Diff that triggers security, bug, AND performance findings:
#   • SQL injection (unparameterized user input)
#   • Hardcoded secret / token
#   • N+1 loop / unbounded query pattern
# ---------------------------------------------------------------------------
MINI_DIFF = """\
diff --git a/app.py b/app.py
--- a/app.py
+++ b/app.py
@@ -1,4 +1,8 @@
 import os
 import json
 import hashlib
-print(1)
+def get_user(id):
+   q = f"SELECT * FROM users WHERE id = {id}"  # SQL injection
+   r = json.loads(hashlib.md5(q.encode()).hexdigest())
+   return r
+user_id = input("Enter user ID: ")
+print(get_user(user_id))  # interpolated user input
+ secrets = {"api_key": "sk-1234567890abcdef0123456789abcdef0123456789", "db_password": "hardcoded_secret_12345"}  # hardcoded credentials
+def get_users(user_ids):
+    users = []
+    for uid in user_ids:
+        users.append(json.loads(hashlib.md5(f"SELECT * FROM users WHERE id = {uid}").hexdigest()))  # one query per ID
+"""
# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    # Initialize variables before try/except so exceptions exit cleanly
    # without UnboundLocalError (the try/except below references them).
    elapsed = 0.0
    sf = bf = pf = all_f = dupes = 0
    errors = []
    synth_summary = ""

    # Build the graph (no LLM key needed for compilation; real LLM use
    # requires the appropriate key / env var for the chosen provider).
    graph = build_graph()

    # Local-diff mode: ingest_diff_node sees "diff" in state and never
    # touches DiffFetcher / GitHub API.
    state = empty_state(repo="local/test", pr_number=1, commit_sha="abc123", diff=MINI_DIFF)

    try:
        t0 = time.perf_counter()
        result = graph.invoke(state)
        elapsed = time.perf_counter() - t0
    except Exception as exc:  # noqa: BLE001 - capture any crash
        # Sanitize exception output so no secrets leak.
        safe_exc = str(exc).replace(os.getenv("GITHUB_TOKEN", ""), "REDACTED")
        print(f"graph crashed after {elapsed:.3f}s: {safe_exc}", flush=True)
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
    print(f"elapsed: {elapsed:.3f}s", flush=True)
    print(f"security_findings: {sf}", flush=True)
    print(f"bug_findings:      {bf}", flush=True)
    print(f"performance_findings: {pf}", flush=True)
    print(f"findings (total):  {all_f}", flush=True)
    print(f"duplicates removed: {dupes}", flush=True)
    print(f"errors: {errors}", flush=True)
    print(f"synthesis_output: {synth_summary}", flush=True)


if __name__ == "__main__":
    main()