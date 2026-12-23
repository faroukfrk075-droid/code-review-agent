"""CLI entry point for the code review agent."""

from __future__ import annotations

import argparse
import sys


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Code Review Agent (offline stub / initialization check)"
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Run without LLM or GitHub network calls (default)",
    )
    args = parser.parse_args()
    del args
    print("Code Review Agent initialized")
    print("  providers: OpenRouter and NVIDIA (configured via environment)")
    print("  mode: offline stub; no LLM or GitHub calls made")
    return 0


if __name__ == "__main__":
    sys.exit(main())
