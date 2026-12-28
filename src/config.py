"""Centralized LLM configuration and factory."""

from __future__ import annotations

import os
from typing import Any
import logging

from dotenv import load_dotenv
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

DEFAULT_STRUCTURED_METHOD = "function_calling"


def _load_env() -> None:
    """Load environment variables from .env if present (safe on import)."""
    load_dotenv(override=False)


_load_env()

DEFAULT_OPENROUTER_MODEL = "openrouter/free"
DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_NVIDIA_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
DEFAULT_NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
PLACEHOLDER_KEYS = {
    "your_openrouter_key_here",
    "your_nvidia_api_key_here",
    "your_api_key_here",
    "colle_ta_cle_ici",
}

# LangSmith / tracing configuration (optional, not required)
LANGCHAIN_TRACING_V2 = os.getenv("LANGCHAIN_TRACING_V2", "false")
LANGCHAIN_PROJECT = os.getenv("LANGCHAIN_PROJECT", "code-review-agent")


class LLMConfig(BaseModel):
    """Unified configuration for an OpenRouter or NVIDIA review LLM."""

    provider: str = Field(
        default="openrouter",
        description="LLM provider identifier.",
    )
    api_key_env: str = Field(
        default="OPENROUTER_API_KEY",
        description="Name of the environment variable holding the API key.",
    )
    api_key: str | None = Field(
        default=None, description="API key; normally loaded from api_key_env."
    )
    model: str = Field(default=DEFAULT_OPENROUTER_MODEL)
    base_url: str | None = Field(
        default=DEFAULT_OPENROUTER_BASE_URL,
        description="OpenRouter API base URL.",
    )
    temperature: float = Field(
        default=0.1, description="Sampling temperature (low for deterministic reviews)."
    )
    max_tokens: int | None = Field(
        default=None, description="Max output tokens, if the model supports it."
    )
    timeout: float = Field(
        default=60.0, description="Request timeout in seconds."
    )
    max_retries: int = Field(
        default=2, description="Retry count for transient API failures."
    )
    fallback_provider: str | None = Field(default=None)
    structured_method: str | None = Field(default=None)

    def model_dump_for_llm(self) -> dict[str, Any]:
        """Return kwargs suitable for ChatOpenAI construction."""
        kwargs: dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "timeout": self.timeout,
            "max_retries": self.max_retries,
        }
        if self.api_key is not None:
            kwargs["api_key"] = self.api_key
        if self.base_url:
            kwargs["base_url"] = self.base_url
        if self.max_tokens is not None:
            kwargs["max_tokens"] = self.max_tokens
        return kwargs


def get_llm_config() -> LLMConfig:
    """Build an LLMConfig from environment variables."""
    _load_env()
    requested = (os.getenv("LLM_PROVIDER") or "openrouter").strip().lower()
    if requested not in {"openrouter", "nvidia", "auto"}:
        raise ValueError("LLM_PROVIDER must be one of: openrouter, nvidia, auto")

    if requested == "auto":
        provider = _provider_with_usable_key("openrouter")
        if provider is None:
            provider = _provider_with_usable_key("nvidia")
        if provider is None:
            provider = "openrouter"
    else:
        provider = requested

    fallback = (os.getenv("LLM_FALLBACK_PROVIDER") or "").strip().lower() or None
    if fallback not in {None, "openrouter", "nvidia"}:
        raise ValueError("LLM_FALLBACK_PROVIDER must be openrouter or nvidia")
    if requested == "auto" and fallback is None:
        fallback = "nvidia" if provider == "openrouter" else "openrouter"
    if fallback == provider:
        fallback = None

    return _get_provider_config(provider, fallback=fallback)


def _provider_with_usable_key(provider: str) -> str | None:
    env_name = "OPENROUTER_API_KEY" if provider == "openrouter" else "NVIDIA_API_KEY"
    key = (os.getenv(env_name) or "").strip()
    if key and key.lower() not in PLACEHOLDER_KEYS and not key.lower().startswith("your_"):
        return provider
    return None


def _get_provider_config(provider: str, fallback: str | None = None) -> LLMConfig:
    if provider == "openrouter":
        env_name = "OPENROUTER_API_KEY"
        default_model = DEFAULT_OPENROUTER_MODEL
        # LLM_BASE_URL is an OpenRouter compatibility override. NVIDIA
        # always uses its own endpoint so a leftover OpenRouter value cannot
        # redirect NVIDIA requests.
        default_base_url = os.getenv("LLM_BASE_URL") or DEFAULT_OPENROUTER_BASE_URL
    else:
        env_name = "NVIDIA_API_KEY"
        default_model = DEFAULT_NVIDIA_MODEL
        default_base_url = DEFAULT_NVIDIA_BASE_URL

    api_key = (os.getenv(env_name) or "").strip()
    if not api_key:
        raise ValueError(
            f"{env_name} environment variable is not set. "
            f"Set {env_name} to use the {provider} provider."
        )
    if api_key.lower() in PLACEHOLDER_KEYS or api_key.lower().startswith("your_"):
        raise ValueError(
            f"{env_name} is still set to a placeholder. "
            f"Replace it with a valid {provider} API key."
        )

    model = (os.getenv("LLM_MODEL") or default_model).strip()
    explicit_method = (os.getenv("LLM_STRUCTURED_METHOD") or "").strip() or None
    if explicit_method is not None and explicit_method not in {
        "function_calling",
        "json_schema",
        "json_mode",
    }:
        raise ValueError(
            "LLM_STRUCTURED_METHOD must be one of: function_calling, json_schema, json_mode"
        )

    structured_method = explicit_method or DEFAULT_STRUCTURED_METHOD

    return LLMConfig(
        provider=provider,
        api_key_env=env_name,
        api_key=api_key,
        model=model,
        base_url=default_base_url,
        temperature=float(os.getenv("LLM_TEMPERATURE", "0.1")),
        max_tokens=_optional_int(os.getenv("LLM_MAX_TOKENS")),
        timeout=float(os.getenv("LLM_TIMEOUT", "60")),
        max_retries=int(os.getenv("LLM_MAX_RETRIES", "2")),
        fallback_provider=fallback,
        structured_method=structured_method,
    )


def get_provider_config(provider: str) -> LLMConfig:
    """Resolve one provider without resolving or requiring the selected fallback."""
    return _get_provider_config(provider)


def _optional_int(value: str | None) -> int | None:
    if value is None or value.strip() == "":
        return None
    try:
        return int(value)
    except ValueError:
        return None


def build_llm(config: LLMConfig | None = None):
    """Construct the primary model and optional transient-error fallback."""
    cfg = config or get_llm_config()
    from langchain_openai import ChatOpenAI  # lazy import

    primary = ChatOpenAI(**cfg.model_dump_for_llm())
    if cfg.fallback_provider is None:
        return primary

    try:
        fallback_config = get_provider_config(cfg.fallback_provider)
    except ValueError:
        logger.info(
            "LLM fallback provider %s is unavailable; continuing with %s",
            cfg.fallback_provider,
            cfg.provider,
        )
        return primary

    fallback = ChatOpenAI(**fallback_config.model_dump_for_llm())

    from .fallback import FallbackLLM

    return FallbackLLM(
        primary=primary,
        primary_provider=cfg.provider,
        primary_model=cfg.model,
        fallback=fallback,
        fallback_provider=cfg.fallback_provider,
        fallback_model=fallback_config.model,
    )

def get_llm(config: LLMConfig | None = None):
    """Alias for build_llm, preserving the original helper name."""
    return build_llm(config)