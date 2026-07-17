import pytest

from llmsmith.settings import (
    DEFAULT_YAML, Settings, load_settings, reset_settings,
)


@pytest.fixture(autouse=True)
def _isolate():
    reset_settings(Settings())
    yield
    reset_settings(None)


def test_defaults_load_without_file():
    s = Settings()
    assert s.server.port == 8421
    assert s.models.judge == "mock/judge-large"
    assert s.run_defaults.parallel == 8
    assert s.stats.se_warning_threshold == 0.10


def test_default_yaml_matches_defaults(tmp_path):
    """The commented template written by `llmsmith init` must parse and
    produce the built-in defaults — no drift between the two. Sole allowed
    difference: the template pre-wires the standard env-var key references."""
    p = tmp_path / "llmsmith.yaml"
    p.write_text(DEFAULT_YAML)
    a, b = load_settings(p).model_dump(), Settings().model_dump()
    assert a["providers"]["openai"]["api_key"] == "${OPENAI_API_KEY}"
    assert a["providers"]["anthropic"]["api_key"] == "${ANTHROPIC_API_KEY}"
    a["providers"]["openai"]["api_key"] = b["providers"]["openai"]["api_key"]
    a["providers"]["anthropic"]["api_key"] = b["providers"]["anthropic"]["api_key"]
    assert a == b


def test_yaml_overrides(tmp_path):
    p = tmp_path / "llmsmith.yaml"
    p.write_text("""
models:
  judge: ollama/llama3.1:70b
run_defaults:
  k: 5
  parallel: 2
clustering:
  min_failures: 10
""")
    s = load_settings(p)
    assert s.models.judge == "ollama/llama3.1:70b"
    assert s.run_defaults.k == 5
    assert s.run_defaults.parallel == 2
    assert s.clustering.min_failures == 10
    assert s.server.port == 8421          # untouched sections keep defaults


def test_unknown_key_is_hard_error(tmp_path):
    p = tmp_path / "llmsmith.yaml"
    p.write_text("run_defaults:\n  paralel: 4\n")   # typo
    with pytest.raises(Exception):
        load_settings(p)


def test_literal_api_key_rejected(tmp_path):
    p = tmp_path / "llmsmith.yaml"
    p.write_text('providers:\n  openai:\n    api_key: "sk-live-abc123"\n')
    with pytest.raises(Exception, match="env reference"):
        load_settings(p)


def test_env_ref_api_key_resolves(tmp_path, monkeypatch):
    monkeypatch.setenv("MY_TEST_KEY", "sk-from-env")
    p = tmp_path / "llmsmith.yaml"
    p.write_text('providers:\n  openai:\n    api_key: "${MY_TEST_KEY}"\n')
    s = load_settings(p)
    assert s.providers.openai.api_key == "${MY_TEST_KEY}"   # ref kept, not the secret
    assert s.providers.openai.resolve_key() == "sk-from-env"
    red = s.redacted()
    assert "sk-from-env" not in str(red)                    # never leaks


def test_env_expansion_in_non_secret_values(tmp_path, monkeypatch):
    monkeypatch.setenv("DB_DIR", "/tmp/evals")
    p = tmp_path / "llmsmith.yaml"
    p.write_text('storage:\n  url: "sqlite:///${DB_DIR}/x.db"\n')
    s = load_settings(p)
    assert s.storage.url == "sqlite:////tmp/evals/x.db"


def test_sqlite_url_gets_async_driver():
    s = Settings()
    assert s.storage.async_url.startswith("sqlite+aiosqlite:///")
    s2 = Settings.model_validate({"storage": {"url": "postgresql+asyncpg://h/db"}})
    assert s2.storage.async_url == "postgresql+asyncpg://h/db"


def test_settings_flow_into_synth_and_cluster(tmp_path):
    from llmsmith.core import cluster, synth
    custom = Settings.model_validate({
        "clustering": {"min_failures": 99},
        "synth": {"auto_accept_confidence": 0.9},
    })
    reset_settings(custom)
    assert cluster._cfg().min_failures == 99
    assert synth._cfg().synth.auto_accept_confidence == 0.9
