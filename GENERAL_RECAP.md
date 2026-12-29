# General work recap

## Project

This repository is a LangGraph-based GitHub pull request code-review agent.
The main flow is:

```text
ingest_diff -> route -> security / bug / performance agents -> synthesize
```

The project supports local diffs and GitHub PR diff fetching. It uses
LangChain `ChatOpenAI`, Pydantic structured outputs, LangGraph, OpenRouter,
and NVIDIA NIM.

## Main work completed

### Diff and graph foundations

- Implemented GitHub diff ingestion through `DiffFetcher`.
- Added local-diff and GitHub PR ingestion paths.
- Added LangGraph routing across security, bug-detection, and performance
  agents, followed by synthesis.
- Added defensive parsing, secret redaction, severity normalization,
  structured findings, and deterministic synthesis fallback behavior.
- Added mocked/offline tests and opt-in live tests.

### Provider configuration

- Added support for `LLM_PROVIDER=openrouter`, `nvidia`, and `auto`.
- Added provider-specific API-key resolution and NVIDIA NIM endpoint/model
  defaults.
- Added `LLM_FALLBACK_PROVIDER` support.
- OpenRouter remains the working fallback/default provider for the existing
  OpenRouter setup.
- NVIDIA uses the OpenAI-compatible endpoint
  `https://integrate.api.nvidia.com/v1`.
- `LLM_BASE_URL` is treated as an OpenRouter override and must not redirect
  NVIDIA requests.

### NVIDIA investigation

The former default model was:

```text
nvidia/nemotron-3-ultra-550b-a55b
```

Live checks with the regenerated key showed repeated HTTP 404 responses of
the form:

```text
Function '<redacted-function-id>': Not found for account '<redacted-account-id>'
```

The NVIDIA `/v1/models` catalog exposed this slug and 32 others (33 total),
but plain-text and structured live checks still failed for the 550B model.
Catalog exposure alone therefore did not prove account/function routing.

Two alternative catalog endpoints were tested successfully:

- `nvidia/nemotron-3.5-super-vl-120b-a12b`
- `nvidia/nemotron-3.5-lightning-30b-a3b`

The evidence indicated a 550B-specific routing/access issue rather than an
account-wide NVIDIA outage or a purely project-side issue. It was not enough
to prove LangChain incompatibility or NVIDIA account provisioning; NVIDIA
console/account-side verification remained the external follow-up.

### NVIDIA default switched

The repository now defaults NVIDIA to:

```text
nvidia/nemotron-3.5-super-vl-120b-a12b
```

Documentation and the manual NVIDIA diagnostic were aligned with this slug.
`LLM_FALLBACK_PROVIDER=openrouter` is documented/recommended.

### Live smoke checks

- OpenRouter smoke live checks returned valid structured `ReviewFinding`
  payloads.
- The new NVIDIA default returned a valid structured `ReviewFinding` live,
  both with fallback explicitly disabled and when fallback was configured.
- The full-graph live smoke script was added for opt-in, local-diff graph
  runs.

The full-graph script builds the graph, invokes it with a fixture diff that
contains SQL-injection, secret, and loop/query patterns, and prints finding
counts, duplicates, errors, and synthesis summary. It is intended for manual
live verification and is not an ordinary pytest test.

## Diagnostics and scripts

- `scripts/smoke_live.py`: opt-in single structured `ReviewFinding` smoke.
- `scripts/smoke_graph_live.py`: opt-in full LangGraph live smoke.
- `tests/manual_nvidia_review_check.py`: manual plain-text, function-calling,
  JSON-mode, and direct OpenAI-compatible NVIDIA checks.
- `tests/test_nvidia_config.py`: offline provider, key, structured-method,
  fallback, and 404 classification tests.

Live scripts must remain opt-in and must not be added to ordinary pytest
collection as live-network tests.

## Security and repository hygiene

- API keys and account/function identifiers must never be printed or pasted.
- `.env` is ignored and must remain untracked.
- `.env.example` contains placeholders, not real credentials.
- Live smoke scripts should sanitize provider error bodies.
- `src/fallback.py` was not changed during the NVIDIA default-model update,
  and HTTP 404 remains non-transient/non-fallback behavior.

## Current validation

The latest offline suite run reported:

```text
66 passed, 1 skipped
```

The latest default-model NVIDIA live smoke resolved:

```text
nvidia/nemotron-3.5-super-vl-120b-a12b
```

and returned a valid structured result.

## NVIDIA latency baselines (v2 profiling)

Verified runtimes for the full-graph live smoke script:

- **NVIDIA-only**: ~162s baseline (single provider, no fallback)
- **NVIDIA + OpenRouter fallback**: ~272s baseline (NVIDIA primary with OpenRouter fallback on transient errors)

These timings are documented for future regression checks; see `scripts/smoke_graph_live.py` for the opt-in script entry point.

## Current workspace

Recent commits include:

- NVIDIA default-model switch to
  `nvidia/nemotron-3.5-super-vl-120b-a12b`.
- Runnable full-graph live check and fixture diff commits.

At the time of this recap, `FINAL_REPORT.md` is untracked and is not a
general project recap. `RECAP_TRAVAIL.md` is a historical/recovery note and
should not be treated as the only source of truth.

## Follow-up items

- Use `GENERAL_RECAP.md` as the concise general handoff; keep specialized
  reports such as `FINAL_REPORT.md` only if they remain useful.
- Decide whether `FINAL_REPORT.md` should be committed, renamed, updated, or
  removed. It appears to be an older DiffFetcher-specific report.
- Review `scripts/smoke_graph_live.py` error handling: initialize timing/error
  variables safely before invoking the graph so failures cannot produce an
  additional `UnboundLocalError`.
- Keep graph documentation provider-neutral; some graph comments/docs still
  mention DeepSeek/OpenRouter assumptions.
- Run the full live graph smoke with the final provider configuration and
  retain only sanitized, reproducible output.
- Verify NVIDIA console/project/function availability for the 550B model
  externally if that model may be restored later.
- Commit/push only after reviewing the exact Git diff and status.
