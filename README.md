# Code Review Agent

A LangGraph-based multi-agent system for reviewing GitHub pull request diffs.
The project uses OpenRouter or NVIDIA NIM OpenAI-compatible models through
LangChain `ChatOpenAI`, with specialized security, bug-detection, and
performance agents followed by a final synthesizer.

The implemented workflow can ingest either a unified diff supplied directly
or a GitHub pull request diff fetched from the GitHub REST API.

## Key Features

- LangGraph workflow with diff ingestion, routing, specialized review
  branches, and final synthesis.
- Three implemented LLM review agents:
  - **Security**: injection, secrets, authentication/authorization,
    deserialization, cryptography, and sensitive-data exposure.
  - **Bug detection**: logic errors, crashes, exception handling, edge cases,
    control flow, and incorrect return values.
  - **Performance**: inefficient algorithms/data structures, N+1 operations,
    blocking I/O, memory growth, and scaling costs.
- Direct local unified-diff input without GitHub credentials.
- GitHub PR diff fetching from `https://api.github.com` with optional
  `GITHUB_TOKEN` authentication.
- Pydantic structured output, defensive JSON parsing, secret redaction,
  severity normalization, and a deterministic synthesis fallback.
- Offline unit tests with mocked GitHub responses and injected fake LLMs.

This repository does not implement a dedicated code-quality/style agent.
The bug-detection agent occupies that former pipeline role, and the final
reviewer is instructed not to invent findings.

## Architecture

The compiled graph follows:

```text
ingest_diff -> route -> security_agent
                     -> bug_agent
                     -> performance_agent
                     -> synthesize
```

`ingest_diff` uses local input when the state contains `diff`; otherwise it
expects `repo` and `pr_number` and fetches the GitHub diff. `route` currently
returns all three agents, and LangGraph executes the fixed conditional
branches. The specialized agents write to separate state keys
(`security_findings`, `bug_findings`, and `performance_findings`). Each
branch also contributes to the shared findings state. Every branch edges to
the synthesizer, which consolidates and prioritizes findings and returns
`synthesis_output`.

```mermaid
flowchart LR
    A[Caller state] --> I[ingest_diff]
    I --> R[route]
    R --> S[security_agent]
    R --> B[bug_agent]
    R --> P[performance_agent]
    S --> Y[synthesize / Final Reviewer]
    B --> Y
    P --> Y
    Y --> O[Final state]
```

The routing module uses conditional edges rather than LangGraph `Send`: the
branch set is fixed and known when the graph is constructed.

### Agent Responsibilities

| Agent | Findings key | Responsibility |
| --- | --- | --- |
| Security | `security_findings` | Security vulnerabilities and unsafe practices evidenced in the diff |
| Bug detection | `bug_findings` | Logic and behavior bugs, crashes, edge cases, and error handling |
| Performance | `performance_findings` | Efficiency and scaling problems evidenced in the diff |
| Final Reviewer | `synthesis_output` | Consolidation, deduplication, prioritization, summary, and coverage notes |

The specialized agents request `FindingReport` structured output. The final
reviewer requests `FinalReview`. Failures are captured in the state `errors`
list where possible, and the synthesizer can create a deterministic
consolidation if LLM output cannot be parsed or invocation fails.

## Project Structure

```text
code-review-agent/
├── .env.example
├── .gitignore
├── README.md
├── docker-compose.yml
├── pyproject.toml
├── scripts/
│   └── bench_structured_output.py
├── src/
│   ├── __init__.py
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── base.py
│   │   ├── bug.py
│   │   ├── performance.py
│   │   ├── security.py
│   │   └── synthesizer.py
│   ├── ingestion/
│   │   ├── __init__.py
│   │   └── diff_fetcher.py
│   ├── code_review_agent.egg-info/
│   ├── config.py
│   ├── graph.py
│   ├── main.py
│   ├── router.py
│   ├── schemas.py
│   └── state.py
└── tests/
    ├── __init__.py
    ├── fakes.py
    ├── test_diff_fetcher.py
    ├── test_live_integration.py
    └── test_state.py
```

`src/code_review_agent.egg-info/` is generated package metadata, and
`docker-compose.yml` is currently a commented placeholder rather than a
configured application service.

## Technology Stack

| Area | Implementation |
| --- | --- |
| Workflow | LangGraph `StateGraph` |
| LLM integration | LangChain Core and `langchain-openai` `ChatOpenAI` |
| Provider | OpenRouter and NVIDIA NIM OpenAI-compatible APIs |
| Structured data | Pydantic |
| Environment | `python-dotenv` |
| GitHub diff HTTP | Python `urllib` standard library |
| Tests | pytest |
| Packaging | setuptools via `pyproject.toml` |

The project declares `PyGithub` and `unidiff`, although the current
`DiffFetcher` implementation uses `urllib` and does not currently depend on
those packages for fetching.

## Installation

Prerequisites:

- Python 3.11 or newer.
- A virtual environment tool; Python's built-in `venv` is sufficient.
- Network access and an OpenRouter API key for live LLM calls.

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

If PowerShell script execution is disabled, activate with Command Prompt:

```bat
.venv\Scripts\activate.bat
python -m pip install -e ".[dev]"
```

### Unix-like systems

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

## Environment Variables

Copy [.env.example](.env.example) to `.env`, then replace placeholders:

```dotenv
LLM_PROVIDER=openrouter
OPENROUTER_API_KEY=replace-with-your-key
LLM_BASE_URL=https://openrouter.ai/api/v1
LLM_MODEL=openrouter/free

# NVIDIA alternative
NVIDIA_API_KEY=replace-with-your-nvidia-key
# LLM_PROVIDER=nvidia
# LLM_MODEL=nvidia/nemotron-3.5-super-vl-120b-a12b
LLM_FALLBACK_PROVIDER=openrouter

LLM_TEMPERATURE=0.1
LLM_TIMEOUT=60
LLM_MAX_RETRIES=2

GITHUB_TOKEN=replace-with-your-token

LANGCHAIN_TRACING_V2=false
LANGCHAIN_PROJECT=code-review-agent
LANGCHAIN_API_KEY=
```

Do not commit real API keys or tokens.

| Variable | Required | Purpose |
| --- | --- | --- |
| `OPENROUTER_API_KEY` | Required for live LLM calls | OpenRouter credential; placeholder values are rejected |
| `NVIDIA_API_KEY` | Required when `LLM_PROVIDER=nvidia` | NVIDIA NIM credential; placeholder values are rejected |
| `LLM_MODEL` | Optional | Model identifier; defaults to `openrouter/free` |
| `LLM_BASE_URL` | Optional | OpenRouter-compatible base URL; defaults to `https://openrouter.ai/api/v1` |
| `LLM_TEMPERATURE` | Optional | Sampling temperature; default `0.1` |
| `LLM_MAX_TOKENS` | Optional | Output token limit; unset when empty |
| `LLM_TIMEOUT` | Optional | Request timeout in seconds; default `60` |
| `LLM_MAX_RETRIES` | Optional | Chat model retry count; default `2` |
| `LLM_STRUCTURED_METHOD` | Optional | Structured-output method preference used by agents |
| `GITHUB_TOKEN` | Optional | Bearer token for GitHub PR diff requests |
| `LANGCHAIN_TRACING_V2` | Optional | LangSmith/LangChain tracing switch |
| `LANGCHAIN_PROJECT` | Optional | LangSmith/LangChain project name |
| `LANGCHAIN_API_KEY` | Optional | LangSmith/LangChain tracing credential |
| `LLM_PROVIDER` | Optional | `openrouter`, `nvidia`, or `auto`; default `openrouter` |
| `LLM_FALLBACK_PROVIDER` | Optional | Transient-error fallback provider (`openrouter` or `nvidia`) |
| `CODE_REVIEW_LIVE_TEST` | Test-only | Set to `1` to enable the opt-in live integration test |

NVIDIA uses `https://integrate.api.nvidia.com/v1` and
`nvidia/nemotron-3.5-super-vl-120b-a12b` by default. `LLM_FALLBACK_PROVIDER`
is recommended as `openrouter`. Live checks found account/function routing
404 errors for `nvidia/nemotron-3-ultra-550b-a55b`, while
`nvidia/nemotron-3.5-super-vl-120b-a12b` passed. `LLM_BASE_URL` is treated as
an OpenRouter override and is not used to redirect NVIDIA requests. GitHub
public PR requests can omit `GITHUB_TOKEN`, subject to GitHub API availability
and rate limits.

## Usage

The repository's [src/main.py](src/main.py) is an initialization-only entry
point. Run:

```bash
python -m src.main
```

It prints the initialization message and makes no LLM or GitHub calls. The
review graph is used through Python.

### Local Diff

```python
from src.graph import build_graph

diff = """diff --git a/app.py b/app.py
--- a/app.py
+++ b/app.py
@@ -1 +1 @@
-print("hello")
+print("hello!")
"""

graph = build_graph()
result = graph.invoke({"diff": diff, "findings": []})

print(result["diff_text"])
print(result["synthesis_output"])
```

When `diff` is present, `ingest_diff_node` uses it directly and does not
instantiate `DiffFetcher`.

### GitHub Pull Request

```python
from src.graph import build_graph

graph = build_graph()
result = graph.invoke({
    "repo": "owner/name",
    "pr_number": 123,
})
```

GitHub mode requires both `repo` (`owner/name`) and a positive `pr_number`.
Set `GITHUB_TOKEN` for authenticated/private-repository access where
appropriate. Public requests can be unauthenticated.

For offline graph execution, provide an injected fake model:

```python
from src.graph import build_graph
from tests.fakes import FakeLLM

# FakeLLM or another LangChain-compatible fake can be supplied here.
graph = build_graph(llm_factory=lambda config: FakeLLM())
result = graph.invoke({"diff": "diff --git a/a.py b/a.py\n", "findings": []})
```

The exact fake response sequence must match the graph calls; see
[tests/fakes.py](tests/fakes.py) and [tests/test_state.py](tests/test_state.py)
for complete examples.

## Review Output

A specialized finding is represented as:

```json
{
  "category": "security",
  "severity": "High",
  "file_path": "src/example.py",
  "line_number": 42,
  "title": "Example issue",
  "explanation": "Evidence-backed explanation.",
  "remediation": "Concrete corrective action."
}
```

Severity is normalized to `Critical`, `High`, `Medium`, or `Low`.
`file_path` and `line_number` can be `null` when the model cannot evidence
them; the parser does not fabricate locations.

The final synthesizer normally returns:

```json
{
  "summary": "Overall review summary.",
  "prioritized_findings": [],
  "counts": {
    "Critical": 0,
    "High": 0,
    "Medium": 0,
    "Low": 0
  },
  "coverage_notes": "Optional caveats.",
  "fallback": false
}
```

On deterministic fallback, `synthesis_output` includes repository metadata,
`fallback: true`, collected errors, and a summary indicating that LLM
summarization was unavailable.

## Testing

Run the DiffFetcher tests:

```bash
python -m pytest tests/test_diff_fetcher.py -v
```

Run the complete offline suite:

```bash
python -m pytest tests -v
```

The normal suite is designed not to make live API calls. DiffFetcher tests
mock `urllib.request.urlopen`; graph tests inject offline fake models.

The live integration test is opt-in:

```bash
# Windows PowerShell
$env:CODE_REVIEW_LIVE_TEST="1"
python -m pytest tests/test_live_integration.py -v

# Unix-like
CODE_REVIEW_LIVE_TEST=1 python -m pytest tests/test_live_integration.py -v
```

The live test requires `OPENROUTER_API_KEY` and network access. If
`OPENROUTER_API_KEY` is unset or invalid, the test is skipped or its
configuration check raises/skips according to the test implementation.
The opt-in test exercises a local diff through the live graph; it does not
constitute evidence of live GitHub or OpenRouter success unless it is run
and reported successfully.

The structured-output benchmark can validate imports without live calls:

```bash
python scripts/bench_structured_output.py --no-live
```

Without `--no-live`, it requires `OPENROUTER_API_KEY` and makes live provider
calls.

## Error Handling and Limitations

- GitHub diff fetching validates repository format and positive PR numbers,
  applies a default 1,000,000-character diff limit, and translates HTTP,
  network, timeout, decode, and oversized-diff failures into
  `DiffFetchError`.
- Specialized agents capture invocation/parsing failures in state and should
  not crash the graph for those failures.
- The synthesizer falls back to deterministic consolidation when its LLM
  call or output cannot be handled.
- The CLI is currently informational only; it does not execute the graph.
- The router always schedules all three agents; there is no diff-based
  conditional agent selection implemented.
- No dedicated code-quality/style agent is implemented.
- GitHub mode is implemented through the REST API; no GitHub repository
  browsing or PR-comment posting integration is included.
- Live LLM and GitHub behavior should be considered externally dependent
  and were not assumed to have been tested solely from source inspection.

## Docker

[docker-compose.yml](docker-compose.yml) contains only commented placeholder
configuration and does not define a usable application service.
