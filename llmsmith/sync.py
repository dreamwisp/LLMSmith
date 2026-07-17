"""Registry → DB sync (spec §12.4): decorated evals become suites + checks.

`llmsmith register mypkg.evals` imports the module (running its @eval
decorators), then upserts one Suite per registry entry. Code wins on
conflict: name, description, scoring policy, and the full check list are
overwritten; test cases and run history are never touched.
"""
from __future__ import annotations

import importlib
import json
import os
import sys

from sqlalchemy import delete, select

from llmsmith.core.decorator import registry
from llmsmith.storage.db import init_db, session_factory
from llmsmith.storage.models import CheckRow, Suite


def load_configured_modules() -> list[str]:
    """Import every module listed under `modules:` in llmsmith.yaml so their
    @eval registrations exist in this process (server startup, CLI run)."""
    from llmsmith.settings import get_settings

    cwd = os.getcwd()
    if cwd not in sys.path:
        sys.path.insert(0, cwd)
    loaded = []
    for mod in get_settings().modules:
        importlib.import_module(mod)
        loaded.append(mod)
    return loaded


async def sync_registry(module: str | None = None) -> dict:
    if module:
        # `llmsmith register mypkg.evals` runs from the user's project root,
        # but console scripts don't put the cwd on sys.path — add it.
        cwd = os.getcwd()
        if cwd not in sys.path:
            sys.path.insert(0, cwd)
        importlib.import_module(module)
    entries = registry()
    await init_db()
    sf = session_factory()
    created, updated = [], []
    async with sf() as s:
        for name, entry in entries.items():
            suite = (await s.execute(
                select(Suite).where(Suite.name == name))).scalar_one_or_none()
            if suite is None:
                suite = Suite(name=name, source="manual")
                s.add(suite)
                await s.flush()
                created.append(name)
            else:
                updated.append(name)
            suite.description = entry.description or suite.description
            suite.fn_name = name
            suite.scoring = entry.scoring
            suite.pass_threshold = (entry.pass_threshold
                                    if entry.scoring == "weighted"
                                    else suite.pass_threshold)
            # checks: code wins — replace wholesale (§12.4)
            await s.execute(delete(CheckRow).where(CheckRow.suite_id == suite.id))
            for i, check in enumerate(entry.checks):
                s.add(CheckRow(
                    suite_id=suite.id, check_id=check.check_id, position=i,
                    eval_type=check.eval_type.value,
                    expected_json=(json.dumps(check.expected)
                                   if check.expected is not None else None),
                    params_json=json.dumps(
                        {k: v for k, v in check.params.items() if not callable(v)})
                        if check.params else None,
                    weight=check.weight))
        await s.commit()
    return {"created": created, "updated": updated,
            "total_registered": len(entries)}
