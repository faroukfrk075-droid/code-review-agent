"""Opt-in full-graph live smoke script.

Never imported by pytest, never printing API keys, not touching
FINAL_REPORT.md, .env, src/config.py, or src/fallback.py.

Usage (opt-in, requires LLM key + network):
    LLM_PROVIDER=nvidia LLM_MODEL= LLM_FALLBACK_PROVIDER=openrouter python -m scripts.smoke_graph_live
"""
from __future__ import annotations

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
+import json
+import hashlib
-print(1)
+def get_user(id):
+   +    q = f"SELECT * FROM users WHERE id = {id}"  # SQL injection
+   +    r = json.loads(hashlib.md5(q.encode()).hexdigest())  # hashed payload
+   +    return r
+user_id = input("Enter user ID: ")
+print(get_user(user_id))  # interpolated user input
+ secrets = {"api_key": "sk-1234567890abcdef0123456789abcdef0123456789", "db_password": "hardcoded_secret_12345"}  # hardcoded credentials
+def get_users(user_ids):
+    users = []  # N+1 query pattern: executes a query for each ID
+    for uid in user_ids:
+        users.append(json.loads(hashlib.md5(f"SELECT * FROM users WHERE id = {uid}").hexdigest()))  # one query per ID
+"""