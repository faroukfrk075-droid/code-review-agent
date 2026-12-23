from __future__ import annotations

import pytest

from src.config import (
    DEFAULT_NVIDIA_BASE_URL,
    DEFAULT_NVIDIA_MODEL,
    get_llm_config,
)
from src.fallback import FallbackLLM, is_transient_error


def _clear_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_FALLBACK_PROVIDER", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("LLM_STRUCTURED_METHOD", raising=False)


def test_nvidia_config_resolution(monkeypatch: pytest.MonkeyPatch):
    _clear_fallback(monkeypatch)
    monkeypatch.setenv("LLM_PROVIDER", "nvidia")
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test")
    monkeypatch.setenv("LLM_MODEL", "")
    monkeypatch.setenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")

    cfg = get_llm_config()

    assert cfg.provider == "nvidia"
    assert cfg.base_url == DEFAULT_NVIDIA_BASE_URL
    assert cfg.model == DEFAULT_NVIDIA_MODEL
    assert cfg.api_key_env == "NVIDIA_API_KEY"


def test_nvidia_missing_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LLM_PROVIDER", "nvidia")
    monkeypatch.setenv("NVIDIA_API_KEY", "")

    with pytest.raises(ValueError, match="NVIDIA_API_KEY"):
        get_llm_config()


def test_nvidia_placeholder_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LLM_PROVIDER", "nvidia")
    monkeypatch.setenv("NVIDIA_API_KEY", "your_nvidia_api_key_here")

    with pytest.raises(ValueError, match="placeholder"):
        get_llm_config()


def test_nvidia_structured_method_default(monkeypatch: pytest.MonkeyPatch):
    _clear_fallback(monkeypatch)
    monkeypatch.setenv("LLM_PROVIDER", "nvidia")
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test")
    monkeypatch.setenv("LLM_MODEL", "")

    assert get_llm_config().structured_method == "function_calling"


def test_explicit_structured_method_wins(monkeypatch: pytest.MonkeyPatch):
    _clear_fallback(monkeypatch)
    monkeypatch.setenv("LLM_PROVIDER", "nvidia")
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test")
    monkeypatch.setenv("LLM_MODEL", "")
    monkeypatch.setenv("LLM_STRUCTURED_METHOD", "json_schema")

    assert get_llm_config().structured_method == "json_schema"


class _TransientError(Exception):
    status_code = 429


class _ModelError(Exception):
    status_code = 404


class _FakeModel:
    def __init__(self, response=None, error=None) -> None:
        self.response = response
        self.error = error
        self.calls = 0

    def invoke(self, messages, *args, **kwargs):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.response


def test_transient_error_falls_back():
    primary = _FakeModel(error=_TransientError())
    fallback = _FakeModel(response="fallback")
    llm = FallbackLLM(primary, "openrouter", "openrouter/free", fallback, "nvidia", "nvidia/model")

    assert llm.invoke([]) == "fallback"
    assert primary.calls == 1
    assert fallback.calls == 1


def test_non_transient_error_does_not_fallback():
    primary = _FakeModel(error=_ModelError())
    fallback = _FakeModel(response="fallback")
    llm = FallbackLLM(primary, "openrouter", "openrouter/free", fallback, "nvidia", "nvidia/model")

    with pytest.raises(_ModelError):
        llm.invoke([])
    assert fallback.calls == 0


@pytest.mark.parametrize(
    ("error", "transient"),
    [
        (_TransientError(), True),
        (_ModelError(), False),
        (ValueError("bad config"), False),
        (TimeoutError(), True),
        (ConnectionError(), True),
    ],
)
def test_transient_error_classification(error, transient):
    assert is_transient_error(error) is transient
