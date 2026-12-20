"""LangGraph StateGraph for the multi-agent code review pipeline.

Pipeline:
    ingest_diff -> route -> [security | bug | performance] (parallel)
                 -> synthesize (Final Reviewer)

The `route` node uses **conditional edges** (not `Send`) to fan out to the
three parallel specialized agents. See router.py for the documented design
decision.

All LLM-backed agents use the configured DeepSeek model (via config.get_llm)
with structured output and defensive parsing. The graph can also be built
with an injected model factory (`llm_factory`) so tests can run with fakes
and zero API keys/network. When no factory is provided, agents build the real
LLM lazily on first use.

The graph is built by `build_graph()` and compiled via `.compile()`.
"""

from __future__ import annotations

from typing import Any, Callable

from langgraph.graph import StateGraph

from .agents.base import BaseAgent
from .agents.bug import BugAgent
from .agents.performance import PerformanceAgent
from .agents.security import SecurityAgent
from .agents.synthesizer import SynthesizerAgent
from .config import LLMConfig, build_llm
from .ingestion.diff_fetcher import DiffFetcher
from .router import ALL_AGENTS, route
from .state import ReviewState, empty_state

# A factory that returns a LangChain chat model. Called with an optional
# LLMConfig (None when the caller wants the default environment config).
LLMFactory = Callable[[LLMConfig | None], Any]


def _make_node(agent: BaseAgent):
    """Wrap a BaseAgent.run into a graph-compatible node function."""

    def node(state: ReviewState) -> dict[str, Any]:
        return agent.run(state)

    return node


def ingest_diff_node(state: ReviewState) -> dict[str, Any]:
    """Set diff_text from a local diff or fetch it for a GitHub PR."""
    if "diff" in state:
        diff_text = state["diff"]
        if not isinstance(diff_text, str):
            raise ValueError("Local diff input 'diff' must be a string.")
        return {
            "diff_text": diff_text,
            "ignored_files": [],
        }

    repo = state.get("repo")
    pr_number = state.get("pr_number")
    if not repo or pr_number is None:
        raise ValueError(
            "Provide local diff 'diff', or both 'repo' and 'pr_number' "
            "for GitHub PR ingestion."
        )

    fetcher = DiffFetcher()
    diff_text = fetcher.fetch_diff(repo, pr_number)
    return {
        "diff_text": diff_text,
        "ignored_files": [],
    }


def _build_agents(
    llm_factory: LLMFactory | None = None,
) -> dict[str, BaseAgent]:
    """Instantiate the specialized agents plus the synthesizer.

    If `llm_factory` is provided, it is called once to obtain a shared model
    (tests inject a fake here); otherwise agents default to the configured
    DeepSeek LLM constructed lazily on first use (no network at construction).
    """
    shared_model = llm_factory(None) if llm_factory is not None else None

    if shared_model is not None:
        security = SecurityAgent(llm=shared_model)
        bug = BugAgent(llm=shared_model)
        performance = PerformanceAgent(llm=shared_model)
        synthesizer = SynthesizerAgent(llm=shared_model)
    else:
        security = SecurityAgent()
        bug = BugAgent()
        performance = PerformanceAgent()
        synthesizer = SynthesizerAgent()

    return {
        "security": security,
        "bug": bug,
        "performance": performance,
        "synthesizer": synthesizer,
    }


def build_graph(llm_factory: LLMFactory | None = None):
    """Construct and return a compiled LangGraph StateGraph.

    Args:
        llm_factory: Optional callable returning a LangChain chat model
            (used by tests to inject an offline fake). When omitted, agents
            use the default DeepSeek configuration (lazy; no key needed to
            compile/run stubs, but real LLM use requires DEEPSEEK_API_KEY).

    Returns:
        A compiled StateGraph ready to be invoked with a ReviewState.
    """
    builder = StateGraph(ReviewState)

    # --- Nodes ---
    builder.add_node("ingest_diff", ingest_diff_node)
    builder.add_node("route", lambda state: {"active_agents": list(ALL_AGENTS)})

    agents = _build_agents(llm_factory)
    builder.add_node("security_agent", _make_node(agents["security"]))
    builder.add_node("bug_agent", _make_node(agents["bug"]))
    builder.add_node("performance_agent", _make_node(agents["performance"]))
    builder.add_node("synthesize", _make_node(agents["synthesizer"]))

    # --- Edges ---
    builder.set_entry_point("ingest_diff")
    builder.add_edge("ingest_diff", "route")

    # Conditional fan-out from route to each specialized agent.
    builder.add_conditional_edges(
        "route",
        route,
        {
            "security": "security_agent",
            "bug": "bug_agent",
            "performance": "performance_agent",
        },
    )

    # Each agent feeds into synthesis.
    builder.add_edge("security_agent", "synthesize")
    builder.add_edge("bug_agent", "synthesize")
    builder.add_edge("performance_agent", "synthesize")

    # Synthesize is a terminal node (no outgoing edges -> END).
    builder.set_finish_point("synthesize")

    return builder.compile()


def run_dummy(
    llm_factory: LLMFactory | None = None,
) -> dict[str, Any]:
    """Run the compiled graph on a dummy state and return the final state.

    Used for verification that the graph compiles and invokes. By default it
    uses the real (DeepSeek) agents; with an `llm_factory` it uses an
    injected offline fake (no network, no key).
    """
    graph = build_graph(llm_factory=llm_factory)
    dummy = empty_state(repo="owner/repo", pr_number=1, commit_sha="abc123")
    return graph.invoke(dummy)
