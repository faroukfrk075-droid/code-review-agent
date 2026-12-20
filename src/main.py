"""CLI entry point for the code review agent.

Running `python -m src.main` prints an initialization message and exits 0
without requiring OPENROUTER_API_KEY or calling any LLM. It never prints or
logs API keys.
"""

from __future__ import annotations

import sys


def main() -> int:
    """Print initialization message and return exit code 0."""
    print("Code Review Agent initialized")
    print("  provider: openrouter (ChatOpenAI, default model: openrouter/free)")
    print("  stub/offline mode: no LLM or GitHub calls made")
    return 0


if __name__ == "__main__":
    sys.exit(main())
