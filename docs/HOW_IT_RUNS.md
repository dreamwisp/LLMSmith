# How LLMSmith Actually Runs

*Or: no, it's not a backend you submit jobs to.*

A reasonable first guess about LLMSmith goes like this: "there's a server
running on uvicorn, so when I run an eval or a pytest test, it must get *sent*
to that server somehow — HTTP? a queue?" That guess is wrong in a useful way,
and this doc explains the actual model. If you only read one section, read
the next one.

---

## 1. The one-sentence answer

**LLMSmith is a Python library that three different front doors call
in-process; the only thing they share is a SQLite file, not a network
connection.**

Nothing is ever "sent to the server" to be executed. The eval engine —
`llmsmith.core.runner.execute_run()` — is a plain async function. Whoever
wants an eval run *calls that function inside their own process* and it
writes its results into the database file. The dashboard server is just one
of the callers (and the only one that needs a port).

---

## 2. The mental model

```
                 three front doors, one engine, one file

  ┌─────────────────┐   ┌──────────────────┐   ┌─────────────────────┐
  │  pytest          │   │  CLI / scripts   │   │  Dashboard          │
  │                  │   │  llmsmith run    │   │  (uvicorn+FastAPI)  │
  │  imports engine  │   │  python -m       │   │  browser ⇄ HTTP/SSE │
  │  directly        │   │  examples.…      │   │  server calls the   │
  │                  │   │  imports engine  │   │  engine ITSELF      │
  └────────┬─────────┘   └────────┬─────────┘   └──────────┬──────────┘
           │                      │                        │
           │   await execute_run(run_id)   — same function, in-process
           ▼                      ▼                        ▼
  ┌──────────────────────────────────────────────────────────────────┐
  │              llmsmith.core  (runner, graders, router,            │
  │                      tracer, stats, cluster)                     │
  └──────────────────────────────┬───────────────────────────────────┘
                                 ▼
           tmp_path/test.db   ./llmsmith.db   ./llmsmith.db
           (throwaway)            (shared by CLI and dashboard)
```

Key consequences, all of which we've exercised for real in this repo:

- You can run `python -m examples.ollama_agent` with **the server completely
  stopped**. The run executes, results land in `llmsmith.db`. Start the
  server an hour later and the run is just *there* — the dashboard reads the
  same file.
- pytest never touches your dashboard data: every test creates a **throwaway
  SQLite file** in `tmp_path`. Running the test suite while the server is up
  changes nothing the server can see.
- There is **no job queue, no worker pool, no RPC**. If the calling process
  dies mid-run, the run dies with it (finished trials are already committed;
  the run can be marked orphaned and re-run).

This is axiom A5 from the design spec — *one engine, the CLI and UI expose
the same thing* — taken literally: they don't talk to each other, they both
*are* the engine.

---

## 3. What happens when you…

### 3a. …press ▶ Run eval in the dashboard

The only path where HTTP exists at all — and note what the HTTP is *for*:

```
browser                    FastAPI (same process as engine)          SQLite
   │  POST /api/v1/runs        │                                       │
   ├──────────────────────────►│  INSERT Run(status=pending)  ─────────►
   │  ◄── {run_id} ────────────┤                                       │
   │                           │  asyncio.create_task(                 │
   │                           │      execute_run(run_id, …))          │
   │  GET /runs/{id}/stream    │        │  ← runs INSIDE the server    │
   ├──────────────────────────►│        │    process, on its event loop│
   │  ◄── SSE: trial_complete ─┤◄───────┤  trials commit as they finish►
   │  ◄── SSE: progress ───────┤        │                              │
   │  ◄── SSE: run_complete ───┤        └─ metrics, clustering ────────►
```

The browser's HTTP request doesn't *carry the eval* — it carries a tiny JSON
`{suite_id, k, label}`. FastAPI writes a `Run` row and schedules
`execute_run()` as a background task **on its own asyncio event loop, in the
same Python process**. Model calls, grading, statistics — all of it happens
inside uvicorn's process. The SSE stream is just a progress feed back to the
browser.

### 3b. …run `llmsmith run json-extraction-v1 --k 3`

```
your terminal process
   ├─ import llmsmith           (loads engine + `modules:` from llmsmith.yaml)
   ├─ open ./llmsmith.db        (same file the dashboard uses)
   ├─ INSERT Run row
   ├─ await execute_run(run_id) (blocks until done — no server involved)
   └─ print metrics, exit 0/1/2 (CI gate: 1 = quality fail, 2 = infra error)
```

No port is opened, no request is made. If the dashboard happens to be running
in another terminal, it will *see* this run appear — because both processes
read the same `llmsmith.db`, not because they communicated.

### 3c. …run `pytest`

```
pytest process
   ├─ imports llmsmith like any library
   ├─ tmp_db fixture: creates sqlite in tmp_path (e.g. /tmp/…/test.db)
   ├─ seeds suites/cases, awaits execute_run(...) in-process
   ├─ asserts on the rows it wrote
   └─ tmp dir deleted — nothing ever touched ./llmsmith.db
```

Tests aren't "sent" anywhere for the same reason a pandas test isn't sent to
a pandas server: the engine is a library. The mock provider (`mock/…`) keeps
the whole suite offline and deterministic — 56 tests in ~1 second.

### 3d. …run `python -m examples.ollama_agent`

Same as 3b, but the script also *seeds itself* first: registers its `@eval`
suite (`sync_registry()`), inserts test cases, then awaits `execute_run()`.
The model calls go from **your terminal process directly to Ollama's HTTP
API on localhost:11434** — the one real network hop in the whole story, and
it's to the model server, not to LLMSmith's server.

---

## 4. The SQLite file is the rendezvous point

`./llmsmith.db` (path configurable via `storage.url` in `llmsmith.yaml`) is
the *entire* shared state:

- **Writers**: whichever process is executing a run — the server (dashboard
  runs) or your terminal (CLI/script runs). SQLite runs in WAL mode with a
  5-second busy timeout, so a CLI run and a dashboard run can execute
  concurrently; writes interleave at transaction granularity (one commit per
  trial).
- **Readers**: the dashboard's GET endpoints. Refreshing the runs page is a
  `SELECT`, never a call into the engine. That's why the dashboard shows
  runs it didn't start.
- **Tests**: opt out entirely by pointing the engine at a temp file.

If you delete `llmsmith.db`, you delete history — suites, runs, traces — but
no code or configuration: suites defined with `@eval` come back on the next
`sync_registry()` / server start.

---

## 5. Inside `execute_run()` — the part everyone shares

Whichever door you entered through, the same pipeline runs
([llmsmith/core/runner.py](../llmsmith/core/runner.py)):

1. Load the suite, its checks, its cases, the prompt version — and look up
   whether a registered `@eval` **function** owns this suite.
2. Schedule `cases × k` trials into an `asyncio.TaskGroup` bounded by a
   semaphore (`parallel`).
3. Each trial: set the ambient tracer + tool log (contextvars), then either
   render the prompt version and call the model router, **or call your
   `@eval` function** — whose `llm()` calls, `@traced_tool` calls, and
   LangGraph callbacks all land in the trial's trace.
4. Run every check's grader over the output (+ trace + tool log); compute
   the trial verdict per the scoring policy. Commit trial + grader results +
   spans.
5. After all trials: case-level statistics (pass rate ± SE, CI, pass@k,
   pass^k), failure clustering, metrics snapshot → update the Run row.

Provider errors become `trial.status='error'` and are excluded from pass
rates (errors are not failures — axiom A7). All of this is synchronous with
the calling process; "background" in the dashboard just means "background
task on the server's event loop."

---

## 6. Why the server must *import* your code (`modules:`)

Here's the one place the "no code is sent anywhere" rule bites: when the
dashboard starts a run for a suite backed by an `@eval` **function**, the
server process needs that function *in its own registry* — Python functions
can't travel over HTTP.

That's what the `modules:` key in `llmsmith.yaml` is for:

```yaml
modules:
  - examples.workflow_agent     # imported by the server at startup
  - examples.ollama_agent       # (and by `llmsmith run`) so their @eval
                                # functions are registered in-process
```

At startup the server imports each listed module (running its decorators)
and re-syncs suites/checks from code. Without this, a dashboard-started run
of your suite would fall back to the prompt-template path, because the
function simply doesn't exist in the server's process. `llmsmith register
mypkg.evals` does the same import once, to create/update the suite rows.

---

## 7. Do I need the server for…? (cheat sheet)

| Action | Needs uvicorn running? |
|---|---|
| Run an eval from the CLI or a script | **No** |
| Run pytest | **No** (temp DBs, fully isolated) |
| Real-model evals (Ollama/OpenAI/…) | **No** — the process doing the run talks to the *model's* API directly |
| See results in the dashboard | Yes (it's the thing serving the UI) |
| Start a run from the ▶ button | Yes — and the run executes *inside* the server process |
| Live SSE progress bars | Yes (SSE is a server feature) |
| Human review queue / synth review UI | Yes (or use the HTTP API directly) |
| Have CLI runs show up in the dashboard | Server only needs to be up when you *look* — it reads the shared file |

---

## 8. FAQ / misconceptions

**"So the tests get sent to the server — how?"**
They don't. pytest imports the engine and calls it like any library, against
a throwaway database. The server can be up, down, or nonexistent.

**"Is there a job queue?"**
No. A run executes in whichever process created it: the server (as an asyncio
background task) or your terminal (awaited directly). This is a deliberate
axiom-A1 choice — zero infrastructure — not an accident.

**"Two processes writing one SQLite file — is that safe?"**
Yes, within reason: WAL mode + a 5s busy timeout, and the engine commits in
small per-trial transactions through a single writer session per run. Heavy
concurrent runs from many processes would eventually contend; that's the
point where the spec's opt-in Postgres backend (`storage.url`) exists.

**"What happens if I close the terminal / kill the server mid-run?"**
The run stops; trials already committed stay committed (each trial is its own
transaction), so at most the in-flight trials are lost. The run row stays in
`running` — today you re-run it manually; automatic orphan-marking and
`--resume` are specified in the design doc but not built yet.

**"If I want a real central eval server for my team later?"**
The seams are already in place: the HTTP API (see ARCHITECTURE.md §9 and §11)
is the compatibility boundary, and storage is any SQLAlchemy URL. Point several
thin clients at one server + Postgres and the model becomes client–server —
but that's a deployment choice, not the default architecture.

---

*Deeper internals — module map, grading contracts, statistics, tracing — live
in [ARCHITECTURE.md](../ARCHITECTURE.md).*
