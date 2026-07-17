"""LLMSmith CLI — a thin wrapper over the same engine the UI uses (axiom A5).

Exit codes for `run`: 0 thresholds met, 1 threshold failed, 2 error.
"""
from __future__ import annotations

import asyncio
import json
import sys

import typer
from sqlalchemy import desc, select

from llmsmith import __version__

app = typer.Typer(no_args_is_help=True, add_completion=False,
                  help="LLMSmith — local-first LLM evaluation.")


@app.command()
def version():
    """Print version."""
    typer.echo(f"llmsmith {__version__}")


@app.command()
def init(force: bool = False):
    """Write a commented llmsmith.yaml with all defaults to the current dir."""
    from pathlib import Path

    from llmsmith.settings import DEFAULT_CONFIG_NAME, DEFAULT_YAML

    path = Path.cwd() / DEFAULT_CONFIG_NAME
    if path.exists() and not force:
        typer.echo(f"{path} already exists (use --force to overwrite)", err=True)
        raise typer.Exit(1)
    path.write_text(DEFAULT_YAML)
    typer.echo(f"wrote {path} — every hardcoded default now lives there")


@app.command()
def settings():
    """Show the effective settings (secrets redacted) and where they came from."""
    from llmsmith.settings import config_path, get_settings

    p = config_path()
    typer.echo(f"config file: {p or '(none — built-in defaults)'}")
    typer.echo(json.dumps(get_settings().redacted(), indent=2))


@app.command()
def start(host: str = "", port: int = 0, demo: bool = False):
    """Boot the API + dashboard (host/port default from llmsmith.yaml)."""
    import uvicorn

    from llmsmith.settings import get_settings

    srv = get_settings().server
    host = host or srv.host
    port = port or srv.port
    if demo:
        asyncio.run(_demo(run_evals=True))
    typer.echo(f"LLMSmith dashboard → http://{host}:{port}")
    uvicorn.run("llmsmith.server.app:app", host=host, port=port, log_level="warning")


async def _demo(run_evals: bool = True) -> dict:
    from llmsmith.demo import seed_demo
    return await seed_demo(run_evals=run_evals)


@app.command()
def demo():
    """Seed offline demo data (prompts, suites, runs via the mock provider)."""
    result = asyncio.run(_demo())
    typer.echo(json.dumps(result, indent=2))


@app.command()
def register(module: str):
    """Import a module and sync its @eval decorators into suites + checks.
    Example: llmsmith register mypkg.evals"""
    from llmsmith.sync import sync_registry

    try:
        result = asyncio.run(sync_registry(module))
    except ImportError as exc:
        typer.echo(f"error: cannot import '{module}': {exc}", err=True)
        raise typer.Exit(2)
    typer.echo(json.dumps(result, indent=2))
    if not result["total_registered"]:
        typer.echo("note: module imported but registered no @eval functions", err=True)


@app.command()
def run(suite: str, k: int = 0, seed: int = 0, label: str = "",
        pass_rate_min: float = 0.0, error_rate_max: float = 1.0,
        judge_model: str = "", output: str = "table"):
    """Run a suite against the main prompt version. CI-gate with thresholds.
    --label names the run (auto-generated when omitted);
    k / seed / judge-model default from llmsmith.yaml."""
    async def _run() -> int:
        from llmsmith.core.events import broker
        from llmsmith.core.router import ModelRouter
        from llmsmith.core.runner import execute_run
        from llmsmith.settings import get_settings
        from llmsmith.storage.db import init_db, session_factory
        from llmsmith.storage.models import PromptVersion, Run, Suite

        cfg = get_settings()
        _k = k or cfg.run_defaults.k
        _seed = seed or cfg.run_defaults.seed
        _judge = judge_model or cfg.models.judge
        await init_db()
        from llmsmith.sync import load_configured_modules
        load_configured_modules()   # register configured @eval modules
        sf = session_factory()
        async with sf() as s:
            st = (await s.execute(select(Suite).where(Suite.name == suite))
                  ).scalar_one_or_none()
            if st is None:
                typer.echo(f"error: suite '{suite}' not found", err=True)
                return 2
            pv = (await s.execute(
                select(PromptVersion).where(PromptVersion.is_main_head == True)  # noqa: E712
                .limit(1))).scalar_one_or_none()
            if pv is None:
                typer.echo("error: no main prompt version", err=True)
                return 2
            from llmsmith.labels import auto_run_label
            r = Run(suite_id=st.id, prompt_version_id=pv.id, k=_k, status="pending",
                    label=label.strip() or auto_run_label(st, pv),
                    config_json=json.dumps({"seed": _seed, "judge_model": _judge}))
            s.add(r)
            await s.commit()
            run_id = r.id
        await execute_run(run_id, broker, ModelRouter())
        async with sf() as s:
            r = await s.get(Run, run_id)
            metrics = Run.loads(r.metrics_json) or {}
        if output == "json":
            typer.echo(json.dumps({"run_id": run_id, "status": r.status,
                                   "metrics": metrics}, indent=2, default=str))
        else:
            pr = metrics.get("pass_rate")
            se = metrics.get("pass_rate_se")
            typer.echo(f"run {run_id}  status={r.status}")
            typer.echo(f"  pass_rate   {pr:.3f} ± {se if se is None else round(se, 3)}"
                       if pr is not None else "  pass_rate   n/a")
            for key in ("pass_at_k", "pass_hat_k", "error_rate", "n_failures",
                        "n_errors", "n_clusters", "latency_p90_ms"):
                typer.echo(f"  {key:<12}{metrics.get(key)}")
        if r.status == "failed":
            return 2
        er = metrics.get("error_rate") or 0.0
        if er > error_rate_max:
            typer.echo(f"GATE: error_rate {er:.3f} > {error_rate_max} (infra, exit 2)")
            return 2
        pr = metrics.get("pass_rate") or 0.0
        if pr < pass_rate_min:
            typer.echo(f"GATE: pass_rate {pr:.3f} < {pass_rate_min} (exit 1)")
            return 1
        return 0

    raise typer.Exit(asyncio.run(_run()))


@app.command()
def compare(run_a: str, run_b: str):
    """Paired comparison of two runs (bootstrap CI + McNemar). Exit 1 if significant."""
    async def _cmp() -> int:
        from llmsmith.core import stats
        from llmsmith.storage.db import init_db, session_factory
        from llmsmith.storage.models import Trial

        await init_db()
        sf = session_factory()
        async with sf() as s:
            async def scores(rid: str) -> dict[str, float]:
                trials = list((await s.execute(
                    select(Trial).where(Trial.run_id == rid,
                                        Trial.status == "done"))).scalars())
                by_case: dict[str, list[float]] = {}
                for t in trials:
                    if t.passed is not None:
                        by_case.setdefault(t.test_case_id, []).append(
                            1.0 if t.passed else 0.0)
                return {c: sum(v) / len(v) for c, v in by_case.items()}

            a, b = await scores(run_a), await scores(run_b)
        if not a or not b:
            typer.echo("error: one of the runs has no completed trials", err=True)
            return 2
        c = stats.compare_runs(a, b)
        typer.echo(f"shared cases : {c.n_shared}")
        typer.echo(f"delta (B-A)  : {c.delta:+.4f}")
        typer.echo(f"95% CI       : [{c.ci_lo:+.4f}, {c.ci_hi:+.4f}]")
        typer.echo(f"p (McNemar)  : {c.p_value}")
        typer.echo(f"significant  : {c.significant}")
        return 1 if c.significant else 0

    raise typer.Exit(asyncio.run(_cmp()))


@app.command()
def synth(suite: str, n: int = 20, executor_model: str = "",
          judge_model: str = "", target_model: str = ""):
    """Generate synthetic (x, y) candidates for a suite."""
    async def _synth() -> int:
        from llmsmith.core.router import ModelRouter
        from llmsmith.core import synth as sm
        from llmsmith.storage.db import init_db, session_factory
        from llmsmith.storage.models import Suite, SynthBatch, SynthCandidate, TestCase

        await init_db()
        sf = session_factory()
        async with sf() as s:
            st = (await s.execute(select(Suite).where(Suite.name == suite))
                  ).scalar_one_or_none()
            if st is None:
                typer.echo(f"error: suite '{suite}' not found", err=True)
                return 2
            cases = list((await s.execute(
                select(TestCase).where(TestCase.suite_id == st.id))).scalars())
            seeds = [{"inputs": TestCase.loads(c.inputs_json),
                      "expected_output": c.expected_output} for c in cases]
            try:
                result = await sm.generate(ModelRouter(), seeds, n,
                                           executor_model=executor_model or None,
                                           judge_model=judge_model or None,
                                           target_model=target_model or None)
            except sm.LeakageError as exc:
                typer.echo(f"LEAKAGE: {exc}", err=True)
                return 1
            batch = SynthBatch(suite_id=st.id, status="done", target_n=n,
                               planner_model="cli", executor_model=executor_model,
                               judge_model=judge_model,
                               plan_json=json.dumps(result.plan))
            s.add(batch)
            await s.flush()
            counts: dict[str, int] = {}
            for cand in result.candidates:
                counts[cand.status] = counts.get(cand.status, 0) + 1
                s.add(SynthCandidate(batch_id=batch.id, variant_type=cand.variant_type,
                                     input_json=json.dumps(cand.inputs),
                                     expected_output=cand.expected_output,
                                     confidence=cand.confidence, status=cand.status,
                                     drop_reason=cand.drop_reason))
            await s.commit()
            typer.echo(f"batch {batch.id}: {counts}")
        return 0

    raise typer.Exit(asyncio.run(_synth()))


@app.command()
def export(run: str, output: str = "run-export.json"):
    """Export a run (trials + grader results) as JSON."""
    async def _export() -> int:
        from llmsmith.storage.db import init_db, session_factory
        from llmsmith.storage.models import GraderResultRow, Run, Trial

        await init_db()
        sf = session_factory()
        async with sf() as s:
            r = await s.get(Run, run)
            if r is None:
                typer.echo("error: run not found", err=True)
                return 2
            trials = list((await s.execute(
                select(Trial).where(Trial.run_id == run))).scalars())
            grs = list((await s.execute(
                select(GraderResultRow).where(
                    GraderResultRow.trial_id.in_([t.id for t in trials])))).scalars()) \
                if trials else []
            by_trial: dict[str, list] = {}
            for g in grs:
                by_trial.setdefault(g.trial_id, []).append(
                    {"check_id": g.check_id, "eval_type": g.eval_type,
                     "status": g.status, "passed": g.passed, "score": g.score,
                     "detail": g.detail})
            doc = {"run_id": run, "status": r.status,
                   "metrics": Run.loads(r.metrics_json),
                   "trials": [{"id": t.id, "case_id": t.test_case_id,
                               "trial_index": t.trial_index, "status": t.status,
                               "passed": t.passed, "score": t.score,
                               "output_text": t.output_text,
                               "grader_results": by_trial.get(t.id, [])}
                              for t in trials]}
            with open(output, "w") as f:
                json.dump(doc, f, indent=2, default=str)
            typer.echo(f"wrote {output}")
        return 0

    raise typer.Exit(asyncio.run(_export()))


if __name__ == "__main__":
    sys.exit(app())
