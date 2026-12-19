# Code Review Agent

A LangGraph-based multi-agent system that analyzes GitHub Pull Requests and
produces structured code reviews using **DeepSeek** (via LangChain
`ChatOpenAI`).

## Architecture

Ingestion → Router → Parallel Specialized Sub-Agents → Final Reviewer

- **Ingestion**: fetches the PR diff from GitHub.
- **Router**: decides which specialized agents run (conditional edges, not `Send`).
- **Parallel agents** (each writes to its own isolated state key, so no
  concurrency conflicts):
  - **Security** — injection, secrets, authn/authz, unsafe deserialization.
  - **Bug Detection** — logic errors, crashes, unhandled exceptions, edge cases.
  - **Performance** — inefficient algorithms, N+1 queries, blocking I/O, memory.
- **Final Reviewer** — consolidates, deduplicates, prioritizes
  (Critical > High > Medium > Low), and produces the final structured review.

### LLM

- Provider: **DeepSeek** via `langchain-openai` `ChatOpenAI`.
- Base URL: `https://api.deepseek.com`.
- Default model: `deepseek-chat` (override with `DEEPSEEK_MODEL`).
- Structured outputs via Pydantic schemas with a defensive JSON parser and
  fallback for malformed responses.

### Style/Architecture disposition

The Step 1 **Style/Architecture stub was replaced** (not kept, not merely
refactored). Its pipeline slot is now the **Bug Detection** agent
(`src/agents/bug.py`), and structural concerns are handled by the Final
Reviewer, which does not invent issues. There are no dead stubs.

## Files

```
code-review-agent/
├── src/
│   ├── main.py                 # CLI entry point (prints init message, exit 0)
│   ├── config.py               # Centralized LLMConfig + build_llm/get_llm (DeepSeek)
│   ├── state.py                # ReviewState TypedDict + operator.add reducers
│   ├── schemas.py              # Pydantic: Severity/Finding/FindingReport/FinalReview
│   ├── graph.py                # LangGraph StateGraph (stub-free LLM agents)
│   ├── router.py               # Conditional routing (security, bug, performance)
│   ├── ingestion/diff_fetcher.py   # GitHub PR diff fetcher (stub, no network)
│   └── agents/
│       ├── base.py             # Shared LLM invocation + parsing + redaction
│       ├── security.py         # Security agent (LLM-backed)
│       ├── bug.py              # Bug detection agent (LLM-backed)
│       ├── performance.py      # Performance agent (LLM-backed)
│       └── synthesizer.py      # Final Reviewer (LLM-backed + deterministic fallback)
├── tests/
│   ├── fakes.py                # Offline fake LLM (no network, no keys)
│   └── test_state.py           # State/config/parsing/graph tests (offline)
├── pyproject.toml              # Editable src-layout + dependencies
├── .env.example                # Environment variable template
├── .gitignore                  # Git ignore rules
├── README.md                   # This file
└── docker-compose.yml          # Placeholder (commented)
```

## Setup

```bash
# Create and activate a virtualenv (Python 3.11+)
python -m venv .venv
source .venv/bin/activate   # Linux/macOS
# .venv\Scripts\activate    # Windows PowerShell

# Install the package in editable mode
pip install -e .

# (Optional) install dev dependencies
pip install -e ".[dev]"
```

## Environment

Copy `.env.example` to `.env` and fill in your key:

```bash
cp .env.example .env
# edit .env and set DEEPSEEK_API_KEY (format: sk-...)
```

`get_llm()` / `build_llm()` raise a clear `ValueError` if `DEEPSEEK_API_KEY`
is missing. Importing `src.config` and running the CLI work **without** a key.
API keys are never hardcoded, logged, or printed; logs/state are redacted.

Optional tuning env vars: `DEEPSEEK_MODEL`, `DEEPSEEK_BASE_URL`,
`LLM_TEMPERATURE`, `LLM_MAX_TOKENS`, `LLM_TIMEOUT`, `LLM_MAX_RETRIES`,
`LLM_PROVIDER`.

## Verification

```bash
# 1. CLI entry point (works without DEEPSEEK_API_KEY)
python -m src.main
# -> prints initialization info, exits 0

# 2. Import config without a key (safe)
python -c "import src.config; print('import ok')"

# 3. build_llm raises a clear error without DEEPSEEK_API_KEY
python -c "
from src.config import build_llm
try:
    build_llm()
except ValueError as e:
    print('ValueError:', e)
"

# 4. Run the offline test suite (no API keys, no network)
pytest -q

# 5. Graph smoke test with an injected offline fake
python -c "
from src.graph import run_dummy
from tests.fakes import FakeLLM, make_report_json, make_final_json
fake = FakeLLM(responses=[
    make_report_json([]),
    make_report_json([]),
    make_report_json([]),
    make_final_json('ok', []),
])
result = run_dummy(llm_factory=lambda cfg: fake)
print('graph ok, synthesis:', result['synthesis_output'])
"
```

### Live DeepSeek verification (optional, requires a key and network)

The offline tests do not call DeepSeek. To exercise the real provider:

```bash
python -c "
from src.config import get_llm
from src.agents.security import SecurityAgent
llm = get_llm()  # requires DEEPSEEK_API_KEY
agent = SecurityAgent(llm=llm)
state = {'repo':'owner/repo','pr_number':1,'commit_sha':'abc',
         'diff_text':'--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-x=1\n+y=2\n'}
print(agent.run(state))
"
```

## Notes

- Agents are LLM-backed and use structured output with defensive parsing;
  API failures, rate limits, timeouts, and malformed outputs are captured in
  the state `errors` list instead of crashing the graph. The Final Reviewer
  falls back to deterministic consolidation of collected findings.
- GitHub diff fetching is still a stub (placeholder, no network) in Step 2;
  wire `PyGithub` into `ingestion/diff_fetcher.py` when ready.
- The sandbox used for scaffolding has no egress/dependency access, so live
  DeepSeek calls were not executed here; run the commands above on a machine
  with network and a key to verify live behavior.
