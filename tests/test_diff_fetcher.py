"""Offline unit tests for DiffFetcher (no network calls).

All tests mock ``urllib.request.urlopen`` so no real HTTP request is made.
"""

from __future__ import annotations

import io
import urllib.error
from typing import Any
from unittest import mock

import pytest

from src.ingestion.diff_fetcher import DiffFetcher, DiffFetchError

_VALID_DIFF = (
    "diff --git a/app.py b/app.py\n"
    "--- a/app.py\n"
    "+++ b/app.py\n"
    "@@ -1,3 +1,4 @@\n"
    " import os\n"
    "-print(1)\n"
    "+print(2)\n"
    "+print(3)\n"
)


class _FakeResponse:
    """A minimal file-like response supporting the context-manager protocol."""

    def __init__(self, data: bytes, status: int = 200, headers: dict | None = None) -> None:
        self._data = data
        self.status = status
        self.headers = headers or {}
        self.fp = io.BytesIO(data)

    def read(self, *args: Any, **kwargs: Any) -> bytes:
        return self._data

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *args: Any) -> None:
        return None


def _make_fetcher(monkeypatch: pytest.MonkeyPatch, responses: list[tuple[int, bytes]]) -> DiffFetcher:
    """Patch urlopen to return responses in sequence, then raise an error."""

    def fake_urlopen(request, *args: Any, **kwargs: Any) -> _FakeResponse:
        status, body = responses.pop(0)
        if status >= 400:
            raise urllib.error.HTTPError(
                request.full_url, status, "error", {}, io.BytesIO(body)
            )
        return _FakeResponse(body, status=status)

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    return DiffFetcher()


# ---------------------------------------------------------------------------
# Endpoint construction / headers
# ---------------------------------------------------------------------------


def test_endpoint_construction(monkeypatch: pytest.MonkeyPatch):
    """The GitHub REST endpoint is built correctly from owner/name + PR number."""
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    captured = {}

    def fake_urlopen(request, *args, **kwargs):
        captured["url"] = request.full_url
        captured["headers"] = dict(request.header_items())
        return _FakeResponse(_VALID_DIFF.encode())

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    fetcher = DiffFetcher()
    fetcher.fetch_diff("octocat/Hello-World", 13)

    assert captured["url"] == "https://api.github.com/repos/octocat/Hello-World/pulls/13"
    assert captured["headers"]["Accept"] == "application/vnd.github.v3.diff"
    assert "Authorization" not in captured["headers"]


def test_accept_header_always_present(monkeypatch: pytest.MonkeyPatch):
    """The Accept header is sent regardless of authentication."""
    captured = {}

    def fake_urlopen(request, *args, **kwargs):
        captured["headers"] = dict(request.header_items())
        return _FakeResponse(_VALID_DIFF.encode())

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    DiffFetcher(github_token="token").fetch_diff("a/b", 1)
    assert captured["headers"]["Accept"] == "application/vnd.github.v3.diff"


def test_authorization_header_only_with_token(monkeypatch: pytest.MonkeyPatch):
    """Authorization header present only when a token exists."""
    without_token = {}
    with_token = {}

    def fake_no_token(request, *args, **kwargs):
        without_token.update(dict(request.header_items()))
        return _FakeResponse(_VALID_DIFF.encode())

    def fake_with_token(request, *args, **kwargs):
        with_token.update(dict(request.header_items()))
        return _FakeResponse(_VALID_DIFF.encode())

    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.setattr("urllib.request.urlopen", fake_no_token)
    DiffFetcher().fetch_diff("a/b", 1)
    assert "Authorization" not in without_token

    monkeypatch.setattr("urllib.request.urlopen", fake_with_token)
    DiffFetcher(github_token="ghp_secret12345678901234567890123456789012").fetch_diff("a/b", 1)
    assert with_token["Authorization"] == "Bearer ghp_secret12345678901234567890123456789012"


def test_token_from_environment(monkeypatch: pytest.MonkeyPatch):
    """GITHUB_TOKEN is read from the environment when not passed explicitly."""
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_envtoken12345678901234567890123456789012")
    captured = {}

    def fake_urlopen(request, *args, **kwargs):
        captured["headers"] = dict(request.header_items())
        return _FakeResponse(_VALID_DIFF.encode())

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    DiffFetcher().fetch_diff("a/b", 1)
    assert captured["headers"]["Authorization"] == "Bearer ghp_envtoken12345678901234567890123456789012"


# ---------------------------------------------------------------------------
# Successful fetch
# ---------------------------------------------------------------------------


def test_valid_public_pr_without_token(monkeypatch: pytest.MonkeyPatch):
    """A valid public PR returns the raw unified diff without a token."""
    _make_fetcher(monkeypatch, [(200, _VALID_DIFF.encode())])
    fetcher = DiffFetcher()
    result = fetcher.fetch_diff("owner/name", 7)
    assert result == _VALID_DIFF


def test_fetch_pr_diff_alias(monkeypatch: pytest.MonkeyPatch):
    _make_fetcher(monkeypatch, [(200, _VALID_DIFF.encode())])
    assert DiffFetcher().fetch_pr_diff("owner/name", 7) == _VALID_DIFF


def test_valid_pr_with_token(monkeypatch: pytest.MonkeyPatch):
    """A valid PR with GITHUB_TOKEN returns the diff."""
    _make_fetcher(monkeypatch, [(200, _VALID_DIFF.encode())])
    fetcher = DiffFetcher(github_token="ghp_testtoken12345678901234567890123456789012")
    result = fetcher.fetch_diff("owner/name", 7)
    assert result == _VALID_DIFF


# ---------------------------------------------------------------------------
# Validation errors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "repo",
    ["", "not-a-repo", "owner", "owner//name", "owner/name/extra", " owner/name", "owner/ name"],
)
def test_invalid_repo_format(repo, monkeypatch: pytest.MonkeyPatch):
    """Invalid repository formats raise a clear validation error."""
    fetcher = DiffFetcher()
    with pytest.raises(DiffFetchError, match="Invalid repository format"):
        fetcher.fetch_diff(repo, 1)


def test_invalid_repo_non_string(monkeypatch: pytest.MonkeyPatch):
    fetcher = DiffFetcher()
    with pytest.raises(DiffFetchError, match="Invalid repository format"):
        fetcher.fetch_diff(123, 1)  # type: ignore[arg-type]


@pytest.mark.parametrize("pr_number", [0, -1, -42, "3", 3.0, True, None])
def test_invalid_pr_number(pr_number, monkeypatch: pytest.MonkeyPatch):
    """Missing or invalid PR numbers raise a clear validation error."""
    fetcher = DiffFetcher()
    with pytest.raises(DiffFetchError, match="pull request number"):
        fetcher.fetch_diff("owner/name", pr_number)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# HTTP errors
# ---------------------------------------------------------------------------


def test_http_404_not_found(monkeypatch: pytest.MonkeyPatch):
    _make_fetcher(monkeypatch, [(404, b'{"message":"Not Found"}')])
    fetcher = DiffFetcher()
    with pytest.raises(DiffFetchError, match="not found"):
        fetcher.fetch_diff("owner/name", 999)


def test_http_403_forbidden(monkeypatch: pytest.MonkeyPatch):
    _make_fetcher(monkeypatch, [(403, b'{"message":"Rate limit exceeded"}')])
    fetcher = DiffFetcher()
    with pytest.raises(DiffFetchError, match="forbidden"):
        fetcher.fetch_diff("owner/name", 1)


def test_http_429_rate_limit(monkeypatch: pytest.MonkeyPatch):
    _make_fetcher(monkeypatch, [(429, b'{"message":"API rate limit exceeded"}')])
    fetcher = DiffFetcher()
    with pytest.raises(DiffFetchError, match="rate limit"):
        fetcher.fetch_diff("owner/name", 1)


def test_http_error_does_not_leak_token(monkeypatch: pytest.MonkeyPatch):
    """HTTP error messages never contain the GitHub token."""
    _make_fetcher(monkeypatch, [(403, b"Forbidden")])
    fetcher = DiffFetcher(github_token="ghp_leaktoken12345678901234567890123456789012")
    with pytest.raises(DiffFetchError) as excinfo:
        fetcher.fetch_diff("owner/name", 1)
    assert "ghp_leaktoken" not in str(excinfo.value)


# ---------------------------------------------------------------------------
# Oversized diff
# ---------------------------------------------------------------------------


def test_oversized_diff_rejected(monkeypatch: pytest.MonkeyPatch):
    """Diffs exceeding max_diff_size raise a clear size-limit error."""
    big = ("x" * 5000 + "\n").encode()
    _make_fetcher(monkeypatch, [(200, big)])
    fetcher = DiffFetcher(max_diff_size=100)
    with pytest.raises(DiffFetchError, match="exceeds maximum size"):
        fetcher.fetch_diff("owner/name", 1)


def test_diff_at_limit_allowed(monkeypatch: pytest.MonkeyPatch):
    """A diff exactly at max_diff_size is accepted."""
    data = b"x" * 100
    _make_fetcher(monkeypatch, [(200, data)])
    fetcher = DiffFetcher(max_diff_size=100)
    assert fetcher.fetch_diff("owner/name", 1) == data.decode()


# ---------------------------------------------------------------------------
# Network errors
# ---------------------------------------------------------------------------


def test_network_timeout(monkeypatch: pytest.MonkeyPatch):
    """A request timeout raises a clear timeout error."""

    def fake_urlopen(request, *args, **kwargs):
        raise TimeoutError("timed out")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    fetcher = DiffFetcher(timeout=5.0)
    with pytest.raises(DiffFetchError, match="timed out"):
        fetcher.fetch_diff("owner/name", 1)


def test_network_connection_error(monkeypatch: pytest.MonkeyPatch):
    """A connection failure raises a clear network error."""

    def fake_urlopen(request, *args, **kwargs):
        raise urllib.error.URLError("DNS failure")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    fetcher = DiffFetcher()
    with pytest.raises(DiffFetchError, match="Network error"):
        fetcher.fetch_diff("owner/name", 1)


# ---------------------------------------------------------------------------
# Graph integration: local diff does not call DiffFetcher
# ---------------------------------------------------------------------------


def test_local_diff_ingestion_skips_fetcher(monkeypatch: pytest.MonkeyPatch):
    """Local-diff mode never instantiates/calls DiffFetcher."""
    called = []

    class FailingFetcher:
        def __init__(self, *args, **kwargs):
            called.append("init")

        def fetch_diff(self, *args, **kwargs):
            called.append("fetch")
            raise AssertionError("DiffFetcher must not run in local-diff mode")

    monkeypatch.setattr("src.graph.DiffFetcher", FailingFetcher)

    from src.graph import build_graph
    from tests.fakes import FakeLLM, make_final_json, make_report_json

    def dispatch(messages):
        prompt = "\n".join(str(getattr(m, "content", "")) for m in messages)
        if "Final Reviewer" in prompt:
            return make_final_json("local diff complete", [])
        return make_report_json([])

    fake = FakeLLM(responses=[dispatch, dispatch, dispatch, dispatch])
    graph = build_graph(llm_factory=lambda cfg: fake)
    local_diff = "diff --git a/a.py b/a.py\n"
    result = graph.invoke({"diff": local_diff, "findings": []})

    assert called == []
    assert result["diff_text"] == local_diff
    assert result["synthesis_output"]["summary"] == "local diff complete"


def test_github_ingestion_populates_graph_diff(monkeypatch: pytest.MonkeyPatch):
    """GitHub PR mode calls DiffFetcher and stores the result in diff_text."""
    fetched = _VALID_DIFF
    calls = []

    def fetch_diff(self, repo, pr_number):
        calls.append((repo, pr_number))
        return fetched

    monkeypatch.setattr("src.graph.DiffFetcher.fetch_diff", fetch_diff)

    from src.graph import build_graph
    from tests.fakes import FakeLLM, make_final_json, make_report_json

    def dispatch(messages):
        prompt = "\n".join(str(getattr(m, "content", "")) for m in messages)
        if "Final Reviewer" in prompt:
            return make_final_json("github diff complete", [])
        return make_report_json([])

    fake = FakeLLM(responses=[dispatch, dispatch, dispatch, dispatch])
    graph = build_graph(llm_factory=lambda cfg: fake)
    result = graph.invoke({"repo": "owner/repo", "pr_number": 42, "findings": []})

    assert calls == [("owner/repo", 42)]
    assert result["diff_text"] == fetched
    assert result["synthesis_output"]["summary"] == "github diff complete"
