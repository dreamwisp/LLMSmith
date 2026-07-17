"""Settings — every tunable in one place, loaded from llmsmith.yaml (§16).

Precedence: $LLMSMITH_CONFIG path > ./llmsmith.yaml > built-in defaults.
Rules:
  - unknown keys are hard errors (silent typos in eval config are how teams
    ship on bad data)
  - secrets are env references only: api_key must be "${VAR}" — literals are
    rejected (§15.1); values expand at load time
  - `get_settings()` is a cached singleton; `reset_settings()` re-reads (tests)
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

_ENV_REF = re.compile(r"^\$\{(\w+)\}$")
_ENV_ANY = re.compile(r"\$\{(\w+)\}")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class StorageSettings(_Strict):
    url: str = "sqlite:///./llmsmith.db"

    @property
    def async_url(self) -> str:
        """SQLAlchemy async URL — plain sqlite:// gets the aiosqlite driver."""
        if self.url.startswith("sqlite+aiosqlite"):
            return self.url
        if self.url.startswith("sqlite:"):
            return self.url.replace("sqlite:", "sqlite+aiosqlite:", 1)
        return self.url


class ServerSettings(_Strict):
    host: str = "127.0.0.1"
    port: int = 8421


class ModelSettings(_Strict):
    default: str = "mock/demo-small"    # model under evaluation (per-run override)
    judge: str = "mock/judge-large"     # LLM_JUDGE / LLM_PANEL / RUBRIC / synth filter
    planner: str = "mock/planner"       # synth PLAN phase
    executor: str = "mock/executor"     # synth ACT phase


class ProviderAuth(_Strict):
    api_key: str = ""                    # must be "${ENV_VAR}" in the yaml
    base_url: str | None = None

    @field_validator("api_key", mode="before")
    @classmethod
    def _reject_literal_keys(cls, v):
        """Secrets never live in the config file — env references only."""
        if v and not _ENV_REF.match(str(v)):
            raise ValueError(
                'api_key must be an env reference like "${OPENAI_API_KEY}" — '
                "literal keys in llmsmith.yaml are rejected (spec §15.1)")
        return v

    def resolve_key(self) -> str:
        m = _ENV_REF.match(self.api_key or "")
        return os.environ.get(m.group(1), "") if m else ""


class ProviderSettings(_Strict):
    ollama_url: str = "http://localhost:11434"
    openai: ProviderAuth = Field(default_factory=ProviderAuth)
    anthropic: ProviderAuth = Field(default_factory=ProviderAuth)
    max_concurrent_calls: int = 16      # global router semaphore
    max_retries: int = 3                # per-call retry budget (§5.3)
    backoff_cap_s: float = 30.0


class RunDefaults(_Strict):
    k: int = 1                          # trials per case
    parallel: int = 8                   # concurrent trials per run
    seed: int = 1337                    # base seed; trial seeds derive from it


class StatsSettings(_Strict):
    se_warning_threshold: float = 0.10  # red badge at/above this (axiom A3)
    se_target: float = 0.05             # synth generator sizes suites toward this
    saturated_pass_rate: float = 0.95   # SATURATED badge over the last N runs
    saturated_window: int = 5
    error_rate_alert: float = 0.02      # red error-rate badge (axiom A7)


class SynthSettings(_Strict):
    auto_accept_confidence: float = 0.6
    dedup_threshold: float = 0.95       # cosine sim above this = duplicate
    max_synth_fraction: float = 0.7     # cap on synth share of a suite (§8.4)


class ClusteringSettings(_Strict):
    min_failures: int = 3               # below this, list failures directly
    similarity_threshold: float = 0.35  # greedy agglomeration cutoff


class Settings(_Strict):
    modules: list[str] = Field(default_factory=list)
    # python modules imported at startup (server + CLI) so their @eval /
    # @traced_tool registrations exist in the process that executes runs,
    # e.g. ["examples.workflow_agent", "mypkg.evals"]
    storage: StorageSettings = Field(default_factory=StorageSettings)
    server: ServerSettings = Field(default_factory=ServerSettings)
    models: ModelSettings = Field(default_factory=ModelSettings)
    providers: ProviderSettings = Field(default_factory=ProviderSettings)
    run_defaults: RunDefaults = Field(default_factory=RunDefaults)
    stats: StatsSettings = Field(default_factory=StatsSettings)
    synth: SynthSettings = Field(default_factory=SynthSettings)
    clustering: ClusteringSettings = Field(default_factory=ClusteringSettings)

    def redacted(self) -> dict:
        """Safe-to-display dump: api_key refs shown as set/unset, never values."""
        d = self.model_dump()
        for name in ("openai", "anthropic"):
            ref = d["providers"][name]["api_key"]
            d["providers"][name]["api_key"] = (
                "(set via " + ref + ")" if ref and _lookup_ok(ref) else
                ref + " (env var NOT set)" if ref else "(not configured)")
        return d


def _lookup_ok(ref: str) -> bool:
    m = _ENV_REF.match(ref)
    return bool(m and os.environ.get(m.group(1)))


def _expand_env(node, *, secret_paths: tuple[str, ...] = ("api_key",)):
    """Expand ${VAR} in every string value EXCEPT secrets (those are resolved
    lazily by ProviderAuth.resolve_key so the key never sits in the object)."""
    if isinstance(node, dict):
        return {k: (v if k in secret_paths else _expand_env(v)) for k, v in node.items()}
    if isinstance(node, list):
        return [_expand_env(v) for v in node]
    if isinstance(node, str):
        return _ENV_ANY.sub(lambda m: os.environ.get(m.group(1), ""), node)
    return node


DEFAULT_CONFIG_NAME = "llmsmith.yaml"


def config_path() -> Path | None:
    env = os.environ.get("LLMSMITH_CONFIG")
    if env:
        return Path(env)
    local = Path.cwd() / DEFAULT_CONFIG_NAME
    return local if local.exists() else None


def load_settings(path: Path | None = None) -> Settings:
    path = path or config_path()
    if path is None:
        return Settings()
    if not path.exists():
        raise FileNotFoundError(f"config file not found: {path}")
    raw = yaml.safe_load(path.read_text()) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return Settings.model_validate(_expand_env(raw))


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = load_settings()
    return _settings


def reset_settings(settings: Settings | None = None) -> None:
    """Testing hook: inject explicit settings, or None to force a re-read."""
    global _settings
    _settings = settings


DEFAULT_YAML = """\
# llmsmith.yaml — all keys optional; the values below are the defaults.
# Unknown keys are hard errors on purpose: a typo in eval config should fail
# loudly, not silently run with defaults.

modules: []                           # @eval modules to import at startup, so
                                      # dashboard-started runs can execute them
                                      # e.g. [examples.workflow_agent]

storage:
  url: sqlite:///./llmsmith.db        # any SQLAlchemy URL; WAL auto-enabled for SQLite

server:
  host: 127.0.0.1                     # loopback by default — see spec §15.4
  port: 8421

models:
  default: mock/demo-small            # model under evaluation (per-run override)
  judge: mock/judge-large             # LLM_JUDGE / LLM_PANEL / RUBRIC / synth filter
  planner: mock/planner               # synth PLAN phase
  executor: mock/executor             # synth ACT phase
  # real providers look like: ollama/llama3.1:8b, openai/gpt-4o-mini,
  # anthropic/claude-sonnet-5

providers:
  ollama_url: http://localhost:11434
  openai:
    api_key: "${OPENAI_API_KEY}"      # env references ONLY — literals are rejected
  anthropic:
    api_key: "${ANTHROPIC_API_KEY}"
  max_concurrent_calls: 16            # global LLM-call semaphore
  max_retries: 3                      # retry budget per call (backoff + jitter)

run_defaults:
  k: 1                                # trials per case (pass@k / pass^k need k>1)
  parallel: 8                         # concurrent trials per run
  seed: 1337                          # base seed; per-trial seeds derive from it

stats:
  se_warning_threshold: 0.10          # 'low data' badge at/above this SE (axiom A3)
  se_target: 0.05                     # synth generator sizes suites toward this
  saturated_pass_rate: 0.95           # SATURATED badge threshold ...
  saturated_window: 5                 # ... over this many consecutive runs
  error_rate_alert: 0.02              # red error-rate badge (errors != failures, A7)

synth:
  auto_accept_confidence: 0.6         # judge confidence to skip human review
  dedup_threshold: 0.95               # cosine similarity above this = duplicate
  max_synth_fraction: 0.7             # cap on synthetic share of a suite

clustering:
  min_failures: 3                     # below this, failures are listed directly
  similarity_threshold: 0.35          # greedy agglomeration cutoff
"""
