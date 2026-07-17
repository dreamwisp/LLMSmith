# LLMSmith — Architecture

This document describes the system **as built** (v0.1.0). The aspirational
long-form design lives in `LLMSmith_SysDesign_v3.docx`; where the two differ,
this file is the truth about the code. New here? Read
[docs/HOW_IT_RUNS.md](docs/HOW_IT_RUNS.md) first — it explains the execution
model (library, not job server) that everything below assumes.

---

## 1. Bird's-eye view

One Python process, one SQLite file, zero external services. The dashboard,
the CLI, and CI all drive the same engine.

```
┌──────────────────────────┐        ┌──────────────────────────────┐
│  Dashboard (vanilla JS)  │        │  CLI  (llmsmith ...)         │
│  llmsmith/ui/static/     │        │  llmsmith/cli/main.py        │
│  hash routing · SSE      │        │  CI entry point, exit codes  │
└────────────┬─────────────┘        └──────────────┬───────────────┘
             │ REST /api/v1 + SSE                  │ direct function calls
┌────────────▼──────────────────────────────────────▼───────────────┐
│               FastAPI app — llmsmith/server/app.py                │
│      routes · SSE streaming · background tasks · static UI       │
├───────────────────────────────────────────────────────────────────┤
│                    Core engine — llmsmith/core/                   │
│                                                                   │
│   EvalRunner ──┬── graders/ (16 EvalTypes)                        │
│   (runner.py)  ├── Tracer (tracer.py, contextvar parenting)       │
│                ├── stats.py (THE only stats module)               │
│                └── ClusterEngine (cluster.py)                     │
│                                                                   │
│   SynthGenerator (synth.py, Plan-and-Act)                         │
│   EventBroker (events.py, per-run SSE queues)                     │
│   ModelRouter (router.py) ── mock/ ollama/ openai/ anthropic/     │
├───────────────────────────────────────────────────────────────────┤
│           Storage — llmsmith/storage/ (SQLAlchemy async)          │
│           SQLite + WAL (default) · 14 tables · append-only        │
├───────────────────────────────────────────────────────────────────┤
│           Settings — llmsmith/settings.py ← llmsmith.yaml         │
└───────────────────────────────────────────────────────────────────┘
```

**Dependency rules** (enforced by convention, checked in review):

- `core/` never imports `server/` or `cli/`.
- `server/` and `cli/` both import `core/` — that is what guarantees the
  UI and the CLI can never diverge in behavior (axiom A5).
- Graders never touch the router or the DB. Everything they need arrives via
  `GraderContext` (data + injected callables), so a grader is a pure function
  over `(output, expected, context)`.
- The UI talks HTTP only; it shares no code with Python.
- `settings.py` imports nothing from the rest of the package (leaf module).

---

## 2. Design axioms (the load-bearing ones)

These show up all over the code; knowing them explains most "why is it done
this way" questions.

| # | Axiom | Where it bites |
|---|---|---|
| A3 | **No score without its standard error.** | `stats.py` returns mean+SE+CI together; the UI renders `± pp` everywhere; `se_warning` badge at SE ≥ 0.10. |
| A5 | **One engine.** | CLI `run` and `POST /api/v1/runs` both call `core.runner.execute_run`. |
| A6 | **Data stays local.** | No telemetry, no network unless a provider is configured. The demo runs fully offline on `mock/`. |
| A7 | **Errors are not failures.** | A timeout/500 → `trial.status='error'`, *excluded* from pass-rate denominators, surfaced as `error_rate`. A wrong/refused answer → `passed=false`, counted. CLI exit codes: 1 = quality gate failed, 2 = infra error. |
| A9 | **The unit of independence is the test case, not the trial.** | `stats.suite_summary()` aggregates the k trials of each case first, then computes SE across case means. Naive per-trial SE is forbidden. |

---

## 3. Module map

```
llmsmith/
├── __init__.py          # public SDK surface: eval, Check, EvalType, llm, span, tool, node
├── settings.py          # Settings (pydantic) ← llmsmith.yaml; singleton get_settings()
├── labels.py            # auto_run_label(): "suite · v2 · label · model"
├── sync.py              # sync_registry(): @eval decorators → suites + checks in DB
├── instrument.py        # ambient tracer/tool-log contextvars; llm(), span(),
│                        #   @traced_tool / @traced_node decorators (§8)
├── integrations/
│   └── langchain.py     # LangChain/LangGraph callbacks → spans (SpanBridge)
├── demo.py              # offline demo seeding (3 suites, 4 runs)
├── demo_agents.py       # @eval + @traced_tool demo agent (registers at import)
│
├── core/
│   ├── eval_types.py    # EvalType enum — closed, string values are the storage contract
│   ├── decorator.py     # @eval, Check, EvalEntry, trial scoring policy, _registry
│   ├── graders/
│   │   ├── base.py      # GraderBase, GraderResult, GraderContext, get_grader()
│   │   ├── code_based.py# contains_*, excludes, regex, parse_check, length_range,
│   │   │                #   transcript, custom + tool_calls/state_check stubs
│   │   ├── model_based.py# llm_judge, llm_panel, pairwise, similarity, rubric
│   │   └── human.py     # human_queue → pending_human
│   ├── router.py        # ModelRouter + Mock/Ollama/OpenAI/Anthropic adapters, retries
│   ├── tracer.py        # Tracer: buffers SpanRecords per trial, contextvar parenting
│   ├── runner.py        # execute_run(): trials → grading → metrics → clustering
│   ├── stats.py         # case-level SE, Wilson/t CIs, pass@k, pass^k, compare_runs
│   ├── synth.py         # SynthGenerator: PLAN → ACT → FILTER, leakage guard
│   ├── cluster.py       # failure clustering: TF-IDF cosine, greedy agglomerative
│   └── events.py        # EventBroker: per-run asyncio queues + cancel flags, SSE format
│
├── storage/
│   ├── models.py        # 14 SQLAlchemy models (see §6)
│   └── db.py            # engine/session singletons, WAL pragmas, init_db + col patches
│
├── server/app.py        # all routes, SSE endpoint, background tasks, serves the UI
├── cli/main.py          # typer app: start init settings demo register run compare synth export
└── ui/static/           # index.html, styles.css, app.js — no build step, no framework
```

Tests live in `tests/` (36): stats math, grader contracts, scoring policy,
settings loading, end-to-end demo run, synth + leakage, registry sync.

---

## 4. The two write paths

### 4.1 Eval run lifecycle

```
POST /api/v1/runs {suite_id, k, label?}          llmsmith run <suite> --k 3
        │                                                 │
        ▼                                                 ▼
   INSERT Run(status=pending, label, config_json snapshot)
        │
        ▼  asyncio.create_task (server) / awaited (CLI)
   core.runner.execute_run(run_id, broker, router)
        │
        ├─ load suite, checks, cases, prompt version
        ├─ TaskGroup + Semaphore(parallel)          ← settings.run_defaults.parallel
        │    for each case × trial_index < k:
        │       seed = f(base_seed, case, index)    ← reproducible
        │       messages = render(prompt_version, case.inputs)
        │       resp = Tracer.traced_call(router, messages)   ← span recorded ok OR error
        │       for check in checks:
        │           grader = get_grader(check.eval_type)
        │           result = grader.grade(output, expected, GraderContext(...))
        │       trial.passed / trial.score per scoring policy ('all' | 'weighted')
        │       persist trial → flush → grader_results + spans   (FK ordering!)
        │       broker.publish(trial_complete, progress)         → SSE
        │
        ├─ stats.suite_summary(scores_by_case)      ← case-level (A9)
        ├─ compute_metrics() → metrics_json snapshot (§10 registry)
        ├─ cluster_failures() → failure_clusters + trial_clusters
        └─ UPDATE Run(status=done, pass_rate, se, pass@k, pass^k)
           broker.publish(run_complete)
```

Key detail: each trial persists in its **own session** guarded by a shared
`asyncio.Lock` (SQLite single-writer), and the trial row is flushed **before**
grader results/spans are added — SQLAlchemy does not order cross-table inserts
by FK when no `relationship()` is mapped.

Judge calls made *during grading* go through the same tracer with
`purpose='judge'`, so a trial's trace shows both the target call and any
judge calls.

### 4.2 Synth batch lifecycle

```
POST /api/v1/synth {suite_id, target_n}          llmsmith synth <suite> --n 20
        │
        ├─ leakage guard: executor/judge model != model under eval (§8.1)
        ├─ INSERT SynthBatch(status=running)
        ▼
   core.synth.generate(router, seed_cases, target_n)
        │
        ├─ PLAN    planner model → [{variant_type, count, instructions}]
        ├─ ACT     mock/ → deterministic rule-based mutations (offline demo)
        │          real models → JSON-array generation prompt
        └─ FILTER  1 schema (x keys match seed)      → dropped + reason
                   2 dedup (cosine > 0.95)           → dropped + reason
                   3 faithfulness judge on (x,y)     → confidence
                   4 diversity trim to target_n (round-robin by variant)
        │
        ▼
   candidates: auto_accepted (conf ≥ 0.6) | review_queue | dropped
   POST /synth/{id}/review {accept:[ids]}  →  new TestCase rows, source='synth'
```

---

## 5. Grading contracts

```
EvalType (closed enum, string values = storage contract, never renamed)
   │
   ▼
Check(eval_type, expected, weight, params, check_id)
   • validated at definition time (_validate_expected, §3.5 type table)
   • check_id defaults to '<eval_type>-<index>', persisted on every result
   │
   ▼
GraderBase.grade(output, expected, context) → GraderResult
   • status='ok'            → passed + score ∈ [0,1] required
   • status='error'         → grader/infra problem; verdict fields must be None
   • status='pending_human' → HUMAN_QUEUE or judge escape hatch; excluded from
                              aggregates until reviewed (never coerced to 0.5)
   │
   ▼
EvalEntry scoring policy:
   • scoring='all'      → trial.passed = AND of ok-status checks (default)
   • scoring='weighted' → trial.score  = Σ(score·weight)/Σ(weight) vs pass_threshold
   • both a bool and a continuous score are stored on every trial
```

`TOOL_CALLS` grades the trial's **tool log** (fed by `@traced_tool` and the
LangChain bridge, §8). `expected` is a list of tool names or
`{"name", "params": {subset}}` dicts; defaults follow Anthropic's "grade what
was produced, not the path": `ordered=False`, `strict=False`, and the score
is the fraction of required calls found. `ordered=True` demands the required
calls form an in-order subsequence; `strict=True` penalises unexpected tools.
`STATE_CHECK` (environment assertions) remains a stub.

Security posture inside graders:

- `PARSE_CHECK` **parses, never executes**: `ast.parse` / `json.loads` /
  `yaml.safe_load`; model output is hostile input by default.
- LLM judges: output wrapped in `<output_to_grade>` delimiters, system prompt
  declares it untrusted data, responses must match a strict JSON schema, and
  `PAIRWISE` always judges both orders (position debiasing) — disagreement is
  a tie with `position_bias_detected`.
- `CUSTOM` scorers run in-process (trusted-operator model); a scorer crash is
  contained as a grader error, not a run abort.

---

## 6. Data model

```
prompts 1─* prompt_versions          suites 1─* checks
                 │                      │ 1─* test_cases (source: manual|synth|from_trace)
                 │                      │
                 └────────┬─────────────┘
                          ▼
                        runs (label, k, status, config_json snapshot, metrics_json)
                          │ 1─* trials (status: pending|running|done|error,
                          │            passed, score, seed)
                          │        │ 1─* grader_results (check_id, status, passed,
                          │        │                     score, grader_version)
                          │        │ 1─* llm_spans (parent_span_id self-FK,
                          │        │                messages_in/out, tokens, cost,
                          │        │                latency, purpose: trial|judge)
                          │        └─* trial_clusters ─── failure_clusters
                          │
synth_batches 1─* synth_candidates   human_reviews *─1 grader_results
```

Invariants:

- **Append-only**: trials, spans, grader results are never updated after
  insert — with exactly one exception: a human review performs the single
  permitted transition `pending_human → ok` on a grader result.
- **Reproducibility**: `runs.config_json` snapshots parallel/seed/judge at
  creation; every trial stores its derived seed.
- JSON columns are TEXT (SQLite); `JsonMixin.dumps/loads` handles (de)serialization.
- Migrations: `create_all` for new tables + a small column-patch table in
  `db.py` (`_ADDED_COLUMNS`) for post-release additions. Alembic is the
  planned replacement when the schema stabilizes.

---

## 7. Statistics — why the numbers are shaped this way

All math lives in `core/stats.py` and nowhere else. Pure stdlib.

| Quantity | Method | Why |
|---|---|---|
| pass rate SE | SE over **case means**, not trials | k trials of one case share an input → correlated; per-trial SE understates uncertainty 2–3× (axiom A9) |
| CI, binary @ k=1 | Wilson score interval | keeps coverage at p≈0/1 and small n, stays inside [0,1] — where eval suites live |
| CI, k>1 / continuous | t interval over case means, clamped to [0,1] | case means are no longer binary |
| pass@k | `1 − C(n−c,k)/C(n,k)` | unbiased estimator (Chen et al. 2021) |
| pass^k | `C(c,k)/C(n,k)` | exact hypergeometric; `(c/n)^k` is biased upward at small n |
| compare runs | paired over shared cases: percentile bootstrap (resampling **cases**) + exact McNemar on discordant pass/fail pairs | pairing removes between-case difficulty variance; far more sensitive than comparing two independent means |

`llmsmith compare` exit code 1 ⇔ significant difference. The dashboard's
verdict banner is the same computation.

---

## 8. Model routing & tracing

```
ModelRouter.call(messages, "provider/model", seed=, purpose=)
   │  semaphore (settings.providers.max_concurrent_calls)
   │  retries: 429/5xx/timeouts → exp backoff + jitter (max_retries, backoff_cap_s)
   │           AuthError / TerminalProviderError (bad key, missing package,
   │           unknown model) → fail immediately, retrying cannot help
   ▼
built-in adapters:  mock/ (deterministic offline pseudo-LLM — plays targets
                    AND judges; the whole demo/test story runs on it)
                    ollama/ · openai/ · anthropic/
universal fallback: any OTHER prefix → LangChainAdapter, which delegates to
                    init_chat_model("provider:model") — groq/, mistralai/,
                    google_genai/, … work with 'llmsmith[langchain]' + the
                    matching langchain-<provider> package installed
```

Why not init_chat_model for everything? The router is the choke point where
the invariants live — mock provider, purpose threading, never-cache-trials,
the A7 error taxonomy, one semaphore — and LLMSmith's core stays dependency-
light (axiom A1). The fallback gives LangChain's provider breadth without
making LangChain a required dependency or giving up those invariants.

`Tracer` wraps every routed call. Parent spans are tracked with a
**contextvar**, not a stack — a stack mis-parents spans when concurrent tool
calls fire inside one trial. Spans are recorded on success *and* failure
(status + exception text) and buffered in memory; the runner persists them
with the trial. Trial calls are **never cached** — repeated trials exist to
sample the output distribution; caching would fabricate consistency and
corrupt pass@k.

Spans are typed (`llm | judge | tool | node | chain`) and named, so a trace
is a full execution tree, not just model calls. Instrumentation layers
(`llmsmith/instrument.py`, `llmsmith/integrations/`), use whichever fits:

```
1. llm(messages)                      routed + traced model call (tokens, cost)
2. @traced_tool / @traced_node        decorate a function once — every call is
   (also: with span("x", "tool"))       a timed span; @traced_tool ALSO records
                                        into the trial's tool log for grading
                                        (NOT named `tool`: langchain's @tool
                                        would collide in agent code)
3. callback_handler()                 LangChain/LangGraph: every graph node,
                                      tool, and model call arrives via the
                                      callback tree (run_id/parent_run_id) and
                                      is bridged into spans — token usage
                                      extracted from LLMResult; Pregel noise
                                      (ChannelWrite, __start__, …) filtered;
                                      framework tools land in the tool log too
```

Two ambient contextvars connect user code to the trial that is executing it:

```
current_tracer    → where spans go          (set by the runner per trial)
current_tool_log  → [{name, args, ok}, …]   (set by the runner per trial)
```

`@traced_tool` wraps sync or async functions, binds call args by name
(`inspect.signature`), records a `tool` span with input/output previews, and
appends `{name, args, ok}` to the tool log — including `ok=False` on raise.
`@traced_node` is the same minus the tool log (pipeline steps aren't tools). That
log is what makes the TOOL_CALLS grader real (§5): checks can assert which
tools ran, with which params, in what order.

When a suite's `fn_name` matches a registered `@eval` function, the runner
executes **that function** instead of rendering a prompt version: it sets the
ambient tracer + tool log, calls `fn(**case.inputs)`, and everything the
function does — `llm()` calls, `@traced_tool`/`@traced_node` calls, `span()`
blocks, or an entire LangGraph run via the callback handler — lands in the
trial's trace. The dashboard renders it as a Langfuse-style waterfall
(nesting, timing bars, per-span tokens/cost) inside the **case examination
drawer** (§9): run → worst case → trial chip → per-check verdict details +
output + waterfall.

---

## 9. Server & UI

- **FastAPI** (`server/app.py`): REST under `/api/v1`, one SSE endpoint
  (`GET /runs/{id}/stream`) fed by `EventBroker` (per-run asyncio queues,
  heartbeat every 15 s, cancel flags for `DELETE /runs/{id}`). Serves the
  built UI at `/`. Binds `127.0.0.1` by default.
- **UI** (`ui/static/app.js`): no framework, no build step. Hash routing
  (`#/overview`, `#/suite/:id`, `#/run/:id`, `#/compare`, `#/synth`,
  `#/review`, `#/prompts`), a tiny `el()` DOM helper, `EventSource` for live
  run progress. Views mirror the API 1:1.
- **Case examination** (the diagnosis workflow): run results default to
  *by case* — one row per test case, sorted worst-first, with per-trial
  pass/fail dots and per-check failure counts. Clicking opens the case
  drawer: inputs (x), reference (y), one chip per trial, and for the selected
  trial the per-check grader details, raw output, and the trace waterfall
  (typed spans, nesting, timing bars, tokens/cost). Span payloads lazy-load
  (`GET /spans/{id}`) only when a waterfall row is expanded. A *by trial*
  flat view remains one toggle away.

---

## 10. Settings

`llmsmith/settings.py` — pydantic models mirroring `llmsmith.yaml`
(`llmsmith init` writes the commented template; `llmsmith settings` and
`GET /api/v1/settings` show the redacted effective config).

- Precedence: `$LLMSMITH_CONFIG` → `./llmsmith.yaml` → built-in defaults.
- **Unknown keys are hard errors** (`extra="forbid"`).
- **Secrets are env references only** (`api_key: "${OPENAI_API_KEY}"`);
  literals rejected at load; resolved lazily, never stored, always redacted.
- Sections: `storage`, `server`, `models` (default/judge/planner/executor),
  `providers` (URLs, keys, retries, concurrency), `run_defaults` (k/parallel/
  seed), `stats` (badge thresholds), `synth`, `clustering`.

Consumers call `get_settings()` at use time (not import time), so tests can
inject via `reset_settings(Settings(...))`.

---

## 11. Extension points

| To add… | Touch |
|---|---|
| a new grader | subclass `GraderBase` in `core/graders/`, decorate with `@register_grader`, add the enum value (ADR required — A4) and a row to the §3.5 type table |
| a new provider | adapter class in `core/router.py` implementing `call()` + `estimate_cost()`, register in `ModelRouter.__init__`, config in `settings.providers` |
| a new metric | compute in `runner.compute_metrics()` (or `stats.py` if it's math), it lands in `metrics_json` automatically; render in `app.js` `kpi()` row |
| a new synth variant | add to `VARIANT_TYPES` + a branch in `_mutate_text` (mock path); LLM path picks it up from the plan automatically |
| a traced tool in code under eval | decorate it with `@traced_tool` (from `llmsmith`) — span + tool-log entry for free; assert on it with a `TOOL_CALLS` check |
| a new API view | route in `server/app.py`, view fn + nav entry in `app.js` |
| a new setting | field on the right pydantic section in `settings.py` + the `DEFAULT_YAML` template (a test asserts the two never drift) |

---

## 12. Known gaps (deliberate, phased)

- `STATE_CHECK` (env-state assertions) is a stub (`NotImplementedError`) —
  it needs a managed environment abstraction; the enum value exists so
  storage never changes (A4). (`TOOL_CALLS` is fully implemented — §5, §8.)
- Judge caching, judge calibration (Cohen's κ), OTLP export, Postgres, and
  auth-beyond-loopback are specified in the design doc but not built.
- Migrations are `create_all` + column patches, not Alembic.
```
