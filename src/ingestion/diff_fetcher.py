"""GitHub PR diff fetching stub.

Provides a stub for fetching a pull request's unified diff from GitHub via
PyGithub. In Step 1 this is intentionally a stub — no network calls are
made and no real GitHub interaction occurs.
"""

from __future__ import annotations

from typing import Optional


class DiffFetcher:
    """Fetches the unified diff for a GitHub pull request.

    Stub implementation for Step 1: the fetch method returns a placeholder
    diff string and does not contact GitHub.
    """

    def __init__(self, github_token: Optional[str] = None) -> None:
        """Initialize the fetcher.

        Args:
            github_token: Optional GitHub personal access token (unused in stub).
        """
        self.github_token = github_token

    def fetch_diff(self, repo: str, pr_number: int) -> str:
        """Return the unified diff for a PR.

        Stub: returns a placeholder diff. No network call is made.

        Args:
            repo: GitHub repository (owner/name).
            pr_number: Pull request number.

        Returns:
            A placeholder unified diff string.
        """
        return (
            f"diff --git a/placeholder.py b/placeholder.py\n"
            f"--- a/placeholder.py\n"
            f"+++ b/placeholder.py\n"
            f"@@ -1 +1 @@\n"
            f"-# placeholder\n"
            f"+# stub diff for {repo} PR #{pr_number}\n"
        )
