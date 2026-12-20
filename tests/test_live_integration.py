"""Opt-in live integration test against the configured OpenRouter model.

Run with:
  CODE_REVIEW_LIVE_TEST=1 python -m pytest tests/test_live_integration.py -q
"""

from __future__ import annotations

import os

import pytest

from src.config import get_llm_config
from src.graph import build_graph


@pytest.mark.skipif(
    os.getenv("CODE_REVIEW_LIVE_TEST") != "1",
    reason="live OpenRouter integration is opt-in",
)
def test_local_diff_end_to_end_with_live_openrouter():
    try:
        get_llm_config()
    except ValueError as exc:
        pytest.skip(str(exc))

    graph = build_graph()
    local_diff = """diff --git a/app/db.py b/app/db.py
--- a/app/db.py
+++ b/app/db.py
@@ -1,3 +1,4 @@
 import sqlite3
 conn = sqlite3.connect("app.db")
-row = conn.execute("SELECT * FROM users WHERE id = " + user_id).fetchone()
+row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
"""

    result = graph.invoke({"diff": local_diff, "findings": []})

    assert result["diff_text"] == local_diff
    assert isinstance(result["findings"], list)
    assert result["synthesis_output"] is not None
