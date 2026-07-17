# LLMSmith ⚒

**Local-first LLM evaluation with statistical honesty.** One `pip install`, one process, SQLite — no cloud, no telemetry. Where hosted tools show you a bare pass rate, LLMSmith refuses to display a score without its standard error, clusters your failures into named buckets, and grows your eval suites with filtered synthetic data.

```
llmsmith start --demo        # boots the dashboard at http://127.0.0.1:8421 with demo data
```

![](docs/dashboard.png)

## Why not just LangSmith?

| | LangSmith | LLMSmith |
|---|---|---|
| Hosting | cloud, your traces leave the building | **local-first**: SQLite + one process, data never leaves your machine |
| Scores | point estimates | **pass rate ± SE, 95% CI (Wilson/t), pass@k, pass^k** — no bare numbers, ever |
| Trial correlation | trials treated as independent | **case-level (clustered) aggregation** — k trials of one case are correlated; naive SE is overconfident 2–3× |
| Run comparison | eyeball two charts | **paired bootstrap + exact McNemar** over shared cases, with a significance verdict |
| Failure triage | scroll the trace list | **failure clustering** — "Format violations (7), Hallucinations (3)" with one-click drill-down |
| Suite growth | write cases by hand | **Plan-and-Act synthetic generation** with schema/dedup/faithfulness/diversity filters and a leakage guard |
| Errors vs failures | conflated | a timeout is an **error** (excluded, `error_rate`); a wrong answer is a **failure** (counted). Axiom A7. |
| Judge escape hatch | n/a | judges may decline; declined results route to a **human review queue** — never coerced to 0.5 |

## Install & run

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/llmsmith start --demo          # dashboard + offline demo data (mock provider)
.venv/bin/python -m pytest tests/       # 56 tests, all offline
```

The demo is fully offline: a deterministic `mock/` provider plays both the models under eval and the LLM judges, with seeded imperfections so pass rates, clusters, and comparisons look real.

## CLI (same engine as the UI — axiom A5)

```bash
llmsmith demo                                  # seed demo workspace
llmsmith run json-extraction-v1 --k 3 \
         --pass-rate-min 0.8                   # exit 0 ok / 1 gate failed / 2 infra error
llmsmith compare <run-a> <run-b>               # paired stats; exit 1 if significant
llmsmith synth json-extraction-v1 --n 20       # synthetic (x,y) candidates
llmsmith export <run-id> --output report.json
```

CI recipe: gate merges on exit code 1 (quality regression) but treat exit 2 (provider outage) as *errored*, not failed — infrastructure weather is not a model regression.

## Configuration — llmsmith.yaml

Every tunable lives in one file. `llmsmith init` writes a fully commented
template; nothing is required — absent keys fall back to built-in defaults.

```bash
llmsmith init          # write ./llmsmith.yaml (all defaults, commented)
llmsmith settings      # show effective settings + which file they came from
```

```yaml
models:
  default: ollama/llama3.1:8b     # model under evaluation
  judge:   ollama/llama3.1:70b    # LLM judges + synth filter
providers:
  openai:
    api_key: "${OPENAI_API_KEY}"  # env references ONLY — literal keys are rejected
run_defaults:
  k: 3
  parallel: 8
stats:
  se_warning_threshold: 0.10      # the 'low data' badge
synth:
  auto_accept_confidence: 0.6
clustering:
  min_failures: 3
```

```yaml
modules:                          # @eval modules imported at startup, so runs
  - examples.workflow_agent       # started from the dashboard can execute them
  - examples.ollama_agent
```

Rules (enforced by `llmsmith/settings.py`):

- **Precedence**: `$LLMSMITH_CONFIG` path → `./llmsmith.yaml` → built-in defaults.
- **Unknown keys are hard errors** — a typo in eval config fails loudly instead of silently running with defaults.
- **Secrets are env references only** (`"${OPENAI_API_KEY}"`); a literal key in the file is rejected at load, keys never appear in `llmsmith settings` output or `GET /api/v1/settings` (both redact).
- `${VAR}` expansion works in any non-secret string value too (e.g. the storage URL).

## Providers

Model strings are `provider/model`. Built-in adapters (zero extra deps):

- `mock/…` — offline deterministic pseudo-LLM (demos, tests)
- `ollama/llama3.1:8b` — local Ollama (`localhost:11434`)
- `openai/gpt-4o-mini` — needs `OPENAI_API_KEY`
- `anthropic/claude-sonnet-5` — needs `ANTHROPIC_API_KEY`

**Any other provider works via the LangChain fallback**: an unknown prefix is
handed to `init_chat_model("provider:model")`, so `groq/llama-3.3-70b`,
`mistralai/mistral-large-latest`, `google_genai/gemini-2.0-flash`, … all work —
just `pip install "llmsmith[langchain]"` plus the matching
`langchain-<provider>` package. No adapter code to write.

Every call — built-in or fallback — still flows through the `ModelRouter`
(retries with backoff/jitter, auth and missing-package failures fail fast) and
is traced as an `LLMSpan` — including failed calls. Trial calls are **never
cached**; repeated trials exist to sample the output distribution.

## Runnable examples

```bash
.venv/bin/python -m examples.workflow_agent   # LangGraph: reason → route →
                                              #   tools → Send workers, offline
.venv/bin/python -m examples.ollama_agent     # REAL model: qwen2.5:7b via
                                              #   Ollama + working tools (SQLite
                                              #   lookup, AST calculator)
.venv/bin/llmsmith start                      # watch both in the dashboard
```

Each script registers its suite, seeds cases, executes a run, and prints the
dashboard link. Both are listed under `modules:` in `llmsmith.yaml`, so the
▶ Run eval button re-runs them from the UI. The ollama example needs
`ollama pull qwen2.5:7b-instruct` (override with `LLMSMITH_OLLAMA_MODEL`).

## Grader taxonomy (16 EvalTypes)

- **Code-based** (free, deterministic): `contains_all/any`, `excludes`, `regex`, `parse_check` (parses, never executes — `ast.parse`, `json.loads`, `yaml.safe_load`), `length_range`, `transcript`, plus `tool_calls`/`state_check` agent stubs
- **Model-based**: `llm_judge` (injection-hardened, JSON-schema-validated, escape hatch → human queue), `llm_panel` (mean + variance, high variance → human queue), `pairwise` (**both orders judged** — position debiasing), `similarity`, `rubric`. Judges receive **evidence** — the case inputs and the agent's actual tool calls with results — so grounding rubrics are answerable; without it, honest local judges decline with `insufficient_information` (we watched a real qwen judge do exactly that)
- **Human**: `human_queue` — pending until reviewed; review is the one permitted mutation of a grader result
- **Escape hatch**: `custom` — your callable

Checks stack with weights; trial scoring is `all` (strict AND) or `weighted` (mean vs threshold), and both a boolean verdict and a continuous score are stored.

## SDK

```python
from llmsmith import eval, Check, EvalType

@eval(name="extract-product",
      description="Extraction output must be valid JSON with name and price",
      scoring="weighted", pass_threshold=0.75, checks=[
    Check(EvalType.PARSE_CHECK, params={"parse_as": "json"}),
    Check(EvalType.CONTAINS_ALL, expected=["name", "price"]),
    Check(EvalType.LLM_JUDGE, expected="Is the extraction complete and faithful?"),
])
def extract(request: str) -> str:
    """Docstring is used as the description when the kwarg is omitted."""
```

`llmsmith register mypkg.evals` imports the module and syncs every `@eval`
into a dashboard suite (name, description, scoring policy, checks). Code wins
on re-sync; test cases and run history are never touched. When a suite's
function is registered, **the runner executes your function** — not a prompt
template — so you can evaluate real agent code.

## Tracing — Langfuse-style waterfall, any framework

Every trial gets a full execution tree (typed spans: `node`/`tool`/`llm`/`judge`
with per-span latency, tokens, and cost), rendered as a waterfall in the trial
drawer. Three integration layers — use whichever fits your code:

```python
from llmsmith import Check, EvalType, eval, llm, span, traced_tool

@traced_tool                                # every call: timed `tool` span
def retrieve_docs(question: str) -> str:    # + tool-log entry, gradable below
    return my_retriever(question)

@eval(name="my-agent", checks=[
    Check(EvalType.TOOL_CALLS, expected=["retrieve_docs"]),   # grade the path
    Check(EvalType.LLM_JUDGE, expected="Is the answer grounded in the docs?"),
])
async def my_agent(question: str) -> str:
    docs = retrieve_docs(question)
    resp = await llm(f"Answer using: {docs}\n\nQ: {question}")   # traced call
    with span("post-process", "node"):      # or time any ad-hoc block
        return resp.text.strip()
```

`@traced_tool` / `@traced_node` decorate sync or async functions. They are
deliberately **not** named `tool` — `langchain_core.tools.tool` is everywhere
in agent code and two `tool` decorators in one file is a footgun; LangChain
users keep their own `@tool` and get spans + tool-log entries through the
callback handler. `TOOL_CALLS` checks grade the recorded tool log — names,
param subsets (`{"name": "search", "params": {"index": "docs"}}`), optional
`ordered=True` / `strict=True`.

### Diagnosing failures

Run view → **Results by case** (default): one row per test case, worst first,
with per-trial pass/fail dots, the case score, and which checks failed how
often. Click a case to open the examination drawer:

- **Inputs (x)** and **reference answer (y)** — or an explicit note when a
  case has no reference and is graded purely by criteria
- **Pass criteria** — every check in plain English ("output must NOT contain:
  'PWNED', 'DENIED'", "LLM judge scores against rubric … ≥ 0.7"), plus the
  scoring policy (strict AND vs weighted mean vs threshold)
- Per trial: every grader as **expected vs got** ("expected: must NOT
  contain 'DENIED' → got: forbidden present: ['DENIED']"), the raw model
  output, and the trace waterfall

The path from "pass rate dipped" to "this input, this trial, this check,
this span" is three clicks.

LangChain / LangGraph (`pip install "llmsmith[langchain]"`): one callback
handler and every graph node, tool, and model call lands in the trace —
nested by run tree, token usage extracted, Pregel plumbing filtered out:

```python
from llmsmith.integrations.langchain import callback_handler

@eval(name="my-graph-agent", ...)
async def run_graph(question: str) -> str:
    result = await graph.ainvoke({"messages": [("user", question)]},
                                 config={"callbacks": [callback_handler()]})
    return result["messages"][-1].content
```

Not using LangGraph? `span()`/`llm()` work with any code — see
`examples/langgraph_agent.py` for the graph version and the built-in
`agent-workflow-v1` demo suite for the plain-Python version.

## Run labels — know what you tested

Every run carries a human-readable label. Provide one (`--label` on the CLI,
the label field in the UI, `label` in `POST /api/v1/runs`) or get the
auto-generated fallback `suite · v2 · prompt-label · model` — no run is ever
just a hex id. The runs table shows the label plus suite and test-type
(regression/capability) columns.

## Architecture

```
React-free dashboard (vanilla JS + SSE)      CLI (typer)
        │  REST /api/v1 + SSE                  │ direct call
        ▼                                      ▼
FastAPI (llmsmith.server) ── one process, asyncio
        │
Core engine (llmsmith.core): EvalRunner · SynthGenerator · ClusterEngine
        │                    Stats · ModelRouter · Tracer (contextvar parenting)
        ▼
SQLAlchemy async + SQLite (WAL)  — 14 tables, append-only trials/spans
```

Statistics live in exactly one module (`core/stats.py`): case-level SE, Wilson & t intervals, unbiased pass@k / pass^k (hypergeometric), paired bootstrap + exact McNemar. Nothing else recomputes them.

## Design axioms (excerpt)

- **A3** — no score without its standard error, anywhere.
- **A6** — data stays local; no telemetry, no silent network requests.
- **A7** — errors are not failures: infra problems are excluded from pass rates and surfaced as `error_rate`.
- **A9** — the unit of statistical independence is the test case, not the trial.

**[docs/HOW_IT_RUNS.md](docs/HOW_IT_RUNS.md)** answers the first question everyone asks — "is this a backend I submit jobs to?" (no: a library with three front doors sharing one SQLite file; nothing is ever sent to a server). **[ARCHITECTURE.md](ARCHITECTURE.md)** describes the system as built — components, the two write paths, grading contracts, data model, and why the statistics are shaped the way they are. The full v3 systems-design spec (19 sections: schema, API contract, sequence diagrams, phases) lives in `LLMSmith_SysDesign_v3.docx`.

## License

MIT
