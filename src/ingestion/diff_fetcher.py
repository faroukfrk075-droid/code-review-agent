"""GitHub PR diff fetching via the GitHub REST API.

Retrieves the unified diff for a pull request using:

    GET https://api.github.com/repos/{owner}/{name}/pulls/{pr_number}
    Accept: application/vnd.github.v3.diff

Supports optional Bearer authentication via GITHUB_TOKEN, a configurable
maximum diff size, and clear error handling for validation failures, HTTP
errors, network failures, and timeouts. The GitHub token is never logged or
included in exception messages.
"""

from __future__ import annotations

import os
import re
import urllib.error
import urllib.request
from io import BytesIO
from typing import Optional

_GITHUB_API_BASE = "https://api.github.com"
_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")

#: Default maximum diff size in characters.
DEFAULT_MAX_DIFF_SIZE = 1_000_000

#: Default request timeout in seconds.
DEFAULT_TIMEOUT = 30.0


class DiffFetchError(Exception):
    """Raised when a GitHub PR diff cannot be fetched.

    The message is safe to log: it never contains the GitHub token.
    """


class DiffFetcher:
    """Fetches the unified diff for a GitHub pull request via the REST API.

    Uses ``urllib`` from the standard library so no additional dependencies
    are required.
    """

    def __init__(
        self,
        github_token: Optional[str] = None,
        *,
        max_diff_size: int = DEFAULT_MAX_DIFF_SIZE,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        """Initialize the fetcher.

        Args:
            github_token: Optional GitHub personal access token. If not
                provided, reads from the GITHUB_TOKEN environment variable.
                Unauthenticated requests are allowed for public PRs.
            max_diff_size: Maximum allowed diff size in characters. Diffs
                larger than this raise DiffFetchError.
            timeout: Request timeout in seconds.
        """
        if github_token is None:
            github_token = os.getenv("GITHUB_TOKEN")
        self.github_token = github_token
        self.max_diff_size = max_diff_size
        self.timeout = timeout

    def fetch_diff(self, repo: str, pr_number: int) -> str:
        """Return the unified diff for a PR.

        Args:
            repo: GitHub repository (owner/name).
            pr_number: Pull request number (positive integer).

        Returns:
            The raw unified diff text.

        Raises:
            DiffFetchError: on validation failure, HTTP errors, network
                failures, timeouts, or oversized diffs.
        """
        self._validate_repo(repo)
        self._validate_pr_number(pr_number)

        url = f"{_GITHUB_API_BASE}/repos/{repo}/pulls/{pr_number}"
        headers = {"Accept": "application/vnd.github.v3.diff"}
        if self.github_token:
            headers["Authorization"] = f"Bearer {self.github_token}"

        request = urllib.request.Request(url, headers=headers, method="GET")

        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                diff_text = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            raise self._http_error(exc, repo, pr_number) from None
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise DiffFetchError(
                    f"Request timed out after {self.timeout}s fetching diff "
                    f"for {repo} PR #{pr_number}"
                ) from None
            raise DiffFetchError(
                f"Network error fetching diff for {repo} PR #{pr_number}: "
                f"{exc.reason}"
            ) from None
        except Exception as exc:  # noqa: BLE001 - wrap unexpected failures
            raise DiffFetchError(
                f"Request failed fetching diff for {repo} PR #{pr_number}: {exc}"
            ) from None

        if len(diff_text) > self.max_diff_size:
            raise DiffFetchError(
                f"Diff for {repo} PR #{pr_number} exceeds maximum size "
                f"({len(diff_text)} characters > {self.max_diff_size}). "
                f"Increase max_diff_size or review a smaller PR."
            )

        return diff_text

    def fetch_pr_diff(self, repo: str, pr_number: int) -> str:
        """Compatibility alias for callers that name retrieval by PR."""
        return self.fetch_diff(repo, pr_number)

    @staticmethod
    def _validate_repo(repo: object) -> None:
        if not isinstance(repo, str) or not _REPO_RE.match(repo):
            raise DiffFetchError(
                f"Invalid repository format: {repo!r}. "
                f"Expected 'owner/name' (e.g. 'owner/repo')."
            )

    @staticmethod
    def _validate_pr_number(pr_number: object) -> None:
        if isinstance(pr_number, bool) or not isinstance(pr_number, int):
            raise DiffFetchError(
                f"Invalid pull request number: {pr_number!r}. "
                f"Expected a positive integer."
            )
        if pr_number <= 0:
            raise DiffFetchError(
                f"Invalid pull request number: {pr_number}. "
                f"Expected a positive integer."
            )

    @staticmethod
    def _http_error(
        exc: urllib.error.HTTPError, repo: str, pr_number: int
    ) -> DiffFetchError:
        code = exc.code
        body = ""
        if exc.fp is not None:
            try:
                body = exc.read().decode("utf-8", errors="replace")
            except Exception:  # noqa: BLE001 - body is best-effort
                body = ""

        if code == 404:
            return DiffFetchError(
                f"GitHub PR not found: {repo}#{pr_number} (HTTP 404). "
                f"Check the repository name and pull request number."
            )
        if code == 403:
            return DiffFetchError(
                f"GitHub access forbidden for {repo}#{pr_number} (HTTP 403). "
                f"Check your GITHUB_TOKEN permissions or API rate limit."
            )
        if code == 429:
            return DiffFetchError(
                f"GitHub API rate limit exceeded for {repo}#{pr_number} "
                f"(HTTP 429). Wait before retrying or use an authenticated "
                f"request."
            )
        return DiffFetchError(
            f"GitHub API error fetching diff for {repo}#{pr_number} "
            f"(HTTP {code}): {body}"
        )
