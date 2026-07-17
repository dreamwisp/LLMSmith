"""Async engine/session setup. SQLite runs in WAL mode from day 1 (D2)."""
from __future__ import annotations

from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from llmsmith.settings import get_settings
from llmsmith.storage.models import Base

_engine = None
_session_factory: async_sessionmaker[AsyncSession] | None = None


def get_engine(url: str | None = None):
    global _engine, _session_factory
    if _engine is None:
        url = url or get_settings().storage.async_url
        _engine = create_async_engine(url, echo=False)
        if url.startswith("sqlite"):
            @event.listens_for(_engine.sync_engine, "connect")
            def _set_pragma(dbapi_conn, _record):
                cur = dbapi_conn.cursor()
                cur.execute("PRAGMA journal_mode=WAL")
                cur.execute("PRAGMA busy_timeout=5000")
                cur.execute("PRAGMA foreign_keys=ON")
                cur.close()
        _session_factory = async_sessionmaker(_engine, expire_on_commit=False)
    return _engine


def session_factory() -> async_sessionmaker[AsyncSession]:
    if _session_factory is None:
        get_engine()
    assert _session_factory is not None
    return _session_factory


# columns added after first release; create_all won't alter existing tables,
# so init_db patches them in (poor man's migration until Alembic lands)
_ADDED_COLUMNS = {
    "runs": {"label": "TEXT"},
    "llm_spans": {"name": "TEXT DEFAULT ''", "span_type": "TEXT DEFAULT 'llm'"},
}


async def init_db(url: str | None = None) -> None:
    engine = get_engine(url)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        for table, cols in _ADDED_COLUMNS.items():
            res = await conn.exec_driver_sql(f"PRAGMA table_info({table})")
            existing = {row[1] for row in res.fetchall()}
            for col, ddl in cols.items():
                if existing and col not in existing:
                    await conn.exec_driver_sql(
                        f"ALTER TABLE {table} ADD COLUMN {col} {ddl}")


async def reset_for_tests() -> None:
    global _engine, _session_factory
    if _engine is not None:
        await _engine.dispose()
    _engine = None
    _session_factory = None
