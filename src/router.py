"""Conditional routing logic for the code review graph.

The router inspects the incoming PR state and decides which specialized
agents should run. In Step 1 it routes to all three agents (security, bug,
performance).

Routing decision: conditional edges (not `Send`).

Rather than LangGraph's `Send` (which fans out dynamic parallel branches from
a single node), this graph uses **conditional edges** from `route` to each
agent node. `Send` is better when the number of branches is unknown at
graph-construction time (e.g. one branch per file). Here the branch set is
fixed and known (security / bug / performance), so conditional edges are the
simpler, clearer choice. Each agent node then edges to `synthesize`.

Docstring decision recorded: route uses conditional edges, not Send.
"""

from __future__ import annotations

from typing import Any

from .state import ReviewState


ALL_AGENTS = ["security", "bug", "performance"]


def route(state: ReviewState) -> list[str]:
    """Return the names of the agent nodes to execute.

    Stub: all specialized agents always run in Step 1. In a future version
    this inspects the diff / file types to pick a subset.

    Args:
        state: Current ReviewState.

    Returns:
        The list of agent node names to execute in parallel.
    """
    # In a future version this inspects the diff / file types to pick agents.
    # For Step 1 all three agents always run.
    return list(ALL_AGENTS)


def should_run_security(state: ReviewState) -> bool:
    """Whether the security agent should run for this PR."""
    return "security" in state.get("active_agents", []) or not state.get(
        "active_agents"
    )


def should_run_bug(state: ReviewState) -> bool:
    """Whether the bug detection agent should run for this PR."""
    return "bug" in state.get("active_agents", []) or not state.get(
        "active_agents"
    )


def should_run_performance(state: ReviewState) -> bool:
    """Whether the performance agent should run for this PR."""
    return "performance" in state.get("active_agents", []) or not state.get(
        "active_agents"
    )


def all_agents(state: ReviewState) -> list[str]:
    """Return the list of all specialized agent names."""
    return list(ALL_AGENTS)
