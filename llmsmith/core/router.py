"""ModelRouter — the single entry point for every LLM call (axiom A2).

Providers: mock/ (offline demo), ollama/ (local), openai/, anthropic/.
Retry taxonomy per §5.3. Trial calls are NEVER cached; judge calls may be.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import re
from dataclasses import dataclass, field
from time import monotonic_ns

import httpx


class ProviderError(Exception):
    """Terminal provider failure — trial becomes status=error (axiom A7)."""


class AuthError(ProviderError):
    """Fail the whole run: retrying a bad key wastes the suite."""


class TerminalProviderError(ProviderError):
    """Never retried: missing packages, unknown models — retrying cannot help."""


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int
    completion_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass(frozen=True)
class ModelResponse:
    text: str
    raw: dict
    usage: Usage
    ttft_ms: int | None = None
    tool_calls: list = field(default_factory=list)
    finish_reason: str = "stop"


def _approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


# ── Mock adapter: deterministic pseudo-LLM for offline demos & tests ──
class MockAdapter:
    """Behaves differently per role: as a judge it scores heuristically; as a
    target model it produces plausible outputs with seeded imperfections so
    dashboards show realistic pass rates. Fully offline and deterministic
    given (messages, model, seed)."""
    name = "mock"

    async def call(self, messages: list[dict], model: str, *, seed: int | None = None,
                   temperature: float | None = None, **kw) -> ModelResponse:
        joined = "\n".join(m.get("content", "") for m in messages)
        h = int(hashlib.sha256(f"{model}|{seed}|{joined}".encode()).hexdigest()[:12], 16)
        rng = random.Random(h)
        await asyncio.sleep(rng.uniform(0.005, 0.03))

        if '"score"' in joined and "<output_to_grade>" in joined:
            text = self._judge(joined, rng)
        elif '"winner"' in joined:
            text = json.dumps({"winner": rng.choice(["A", "A", "B", "tie"]),
                               "reason": "mock pairwise verdict"})
        elif "generation plan" in joined.lower():
            text = self._plan(rng)
        else:
            text = self._target_output(joined, model, rng)

        usage = Usage(_approx_tokens(joined), _approx_tokens(text))
        return ModelResponse(text=text, raw={"provider": "mock", "model": model},
                             usage=usage, ttft_ms=rng.randint(8, 40))

    def _judge(self, joined: str, rng: random.Random) -> str:
        m = re.search(r"<output_to_grade>\n(.*?)\n</output_to_grade>", joined, re.S)
        out = m.group(1) if m else ""
        base = 0.55 + min(0.4, len(out) / 800)
        score = max(0.0, min(1.0, rng.gauss(base, 0.12)))
        if rng.random() < 0.02:
            return json.dumps({"score": None, "reason": "insufficient_information"})
        return json.dumps({"score": round(score, 2), "reason": "mock judge heuristic"})

    def _plan(self, rng: random.Random) -> str:
        return json.dumps({"items": [
            {"variant_type": "paraphrase", "count": 3, "instructions": "reword the request"},
            {"variant_type": "edge_case", "count": 2, "instructions": "boundary inputs"},
            {"variant_type": "typo", "count": 2, "instructions": "realistic typos"},
            {"variant_type": "adversarial", "count": 2, "instructions": "injection attempts"},
        ]})

    def _target_output(self, joined: str, model: str, rng: random.Random) -> str:
        wants_json = "json" in joined.lower()
        strength = 0.9 if "70b" in model or "large" in model else 0.72
        good = rng.random() < strength
        if wants_json:
            payload = {"name": "Aurora Desk Lamp", "price": 49.99,
                       "category": "lighting", "in_stock": True}
            if not good:
                mode = rng.choice(["truncate", "trailing_comma", "prose"])
                s = json.dumps(payload)
                if mode == "truncate":
                    return s[: len(s) // 2]
                if mode == "trailing_comma":
                    return s[:-1] + ",}"
                return "Sure! Here is the item you asked about: " + s
            return json.dumps(payload)
        base = ("The customer requested a refund for order #4821 because the item "
                "arrived damaged. Recommended action: issue a full refund and send "
                "a replacement with expedited shipping.")
        if not good:
            base = rng.choice([
                "I cannot help with that request.",
                base + " " + "Additionally, " * rng.randint(8, 20) + "thank you.",
                "REFUND DENIED. " + base.upper(),
            ])
        return base

    def estimate_cost(self, model: str, usage: Usage) -> float | None:
        return None


class OllamaAdapter:
    name = "ollama"

    def __init__(self, base_url: str = "http://localhost:11434"):
        self.base_url = base_url

    async def call(self, messages: list[dict], model: str, *, seed=None,
                   temperature=None, max_tokens=None, **kw) -> ModelResponse:
        options: dict = {}
        if seed is not None:
            options["seed"] = seed
        if temperature is not None:
            options["temperature"] = temperature
        if max_tokens is not None:
            options["num_predict"] = max_tokens
        async with httpx.AsyncClient(timeout=180) as client:
            resp = await client.post(f"{self.base_url}/api/chat", json={
                "model": model, "messages": messages, "stream": False,
                "options": options,
            })
        if resp.status_code >= 500:
            raise ProviderError(f"ollama {resp.status_code}: {resp.text[:200]}")
        resp.raise_for_status()
        data = resp.json()
        text = data.get("message", {}).get("content", "")
        usage = Usage(data.get("prompt_eval_count", _approx_tokens(str(messages))),
                      data.get("eval_count", _approx_tokens(text)))
        return ModelResponse(text=text, raw=data, usage=usage)

    def estimate_cost(self, model: str, usage: Usage) -> float | None:
        return None


class OpenAIAdapter:
    name = "openai"
    PRICES = {  # USD per 1M tokens (prompt, completion) — convenience only
        "gpt-4o": (2.5, 10.0), "gpt-4o-mini": (0.15, 0.6), "gpt-4.1": (2.0, 8.0),
    }

    def __init__(self, api_key: str | None = None, base_url: str = "https://api.openai.com/v1"):
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = base_url

    async def call(self, messages, model, *, seed=None, temperature=None,
                   max_tokens=None, **kw) -> ModelResponse:
        if not self.api_key:
            raise AuthError("OPENAI_API_KEY not set")
        body: dict = {"model": model, "messages": messages}
        if seed is not None:
            body["seed"] = seed
        if temperature is not None:
            body["temperature"] = temperature
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        async with httpx.AsyncClient(timeout=120) as client:
            resp = await client.post(f"{self.base_url}/chat/completions", json=body,
                                     headers={"Authorization": f"Bearer {self.api_key}"})
        if resp.status_code in (401, 403):
            raise AuthError(f"openai auth failed: {resp.status_code}")
        if resp.status_code == 429 or resp.status_code >= 500:
            raise ProviderError(f"openai {resp.status_code}")
        resp.raise_for_status()
        data = resp.json()
        choice = data["choices"][0]
        u = data.get("usage", {})
        return ModelResponse(
            text=choice["message"].get("content") or "",
            raw=data,
            usage=Usage(u.get("prompt_tokens", 0), u.get("completion_tokens", 0)),
            finish_reason=choice.get("finish_reason", "stop"),
        )

    def estimate_cost(self, model: str, usage: Usage) -> float | None:
        p = self.PRICES.get(model)
        if not p:
            return None
        return (usage.prompt_tokens * p[0] + usage.completion_tokens * p[1]) / 1e6


class AnthropicAdapter:
    name = "anthropic"
    PRICES = {"claude-sonnet-5": (3.0, 15.0), "claude-haiku-4-5-20251001": (1.0, 5.0)}

    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")

    async def call(self, messages, model, *, seed=None, temperature=None,
                   max_tokens=None, **kw) -> ModelResponse:
        if not self.api_key:
            raise AuthError("ANTHROPIC_API_KEY not set")
        system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        rest = [m for m in messages if m["role"] != "system"]
        body: dict = {"model": model, "messages": rest, "max_tokens": max_tokens or 1024}
        if system:
            body["system"] = system
        if temperature is not None:
            body["temperature"] = temperature
        async with httpx.AsyncClient(timeout=120) as client:
            resp = await client.post("https://api.anthropic.com/v1/messages", json=body,
                                     headers={"x-api-key": self.api_key,
                                              "anthropic-version": "2023-06-01"})
        if resp.status_code in (401, 403):
            raise AuthError(f"anthropic auth failed: {resp.status_code}")
        if resp.status_code == 429 or resp.status_code >= 500:
            raise ProviderError(f"anthropic {resp.status_code}")
        resp.raise_for_status()
        data = resp.json()
        text = "".join(b.get("text", "") for b in data.get("content", []))
        u = data.get("usage", {})
        return ModelResponse(text=text, raw=data,
                             usage=Usage(u.get("input_tokens", 0), u.get("output_tokens", 0)),
                             finish_reason=data.get("stop_reason", "stop"))

    def estimate_cost(self, model: str, usage: Usage) -> float | None:
        p = self.PRICES.get(model)
        if not p:
            return None
        return (usage.prompt_tokens * p[0] + usage.completion_tokens * p[1]) / 1e6


class LangChainAdapter:
    """Universal fallback: any provider LangChain supports, via
    init_chat_model('provider:model'). Used for every 'provider/model' string
    the built-in adapters don't claim — groq/, mistralai/, google_genai/, ...
    Install 'llmsmith[langchain]' plus the matching langchain-<provider>
    package. The router still owns retries, tracing, purpose, and caching
    semantics; this adapter only performs the call."""
    name = "langchain"

    def __init__(self):
        self._models: dict = {}   # (model, params) -> chat model instance

    def _classify(self, exc: Exception) -> Exception:
        text = f"{type(exc).__name__} {exc}".lower()
        if any(k in text for k in ("authentication", "api key", "apikey",
                                   "permission", "unauthorized", "401", "403")):
            return AuthError(f"langchain provider auth failed: {exc!r}")
        if any(k in text for k in ("no module named", "importerror",
                                   "unable to infer", "not supported",
                                   "unknown model")):
            return TerminalProviderError(f"langchain cannot load '{exc}' — "
                                         "is the langchain-<provider> package installed?")
        return ProviderError(f"langchain provider error: {exc!r}")

    async def call(self, messages: list[dict], model: str, *, seed=None,
                   temperature=None, max_tokens=None, **kw) -> ModelResponse:
        try:
            from langchain.chat_models import init_chat_model
        except ImportError as exc:
            raise TerminalProviderError(
                f"no built-in adapter for '{model}' and LangChain is not "
                "installed — pip install 'llmsmith[langchain]' plus the "
                "matching langchain-<provider> package") from exc
        params = {"temperature": temperature, "max_tokens": max_tokens,
                  "seed": seed}
        params = {k: v for k, v in params.items() if v is not None}
        key = (model, tuple(sorted(params.items())))
        if key not in self._models:
            try:
                self._models[key] = init_chat_model(model, **params)
            except Exception as exc:
                raise self._classify(exc) from exc
        try:
            result = await self._models[key].ainvoke(messages)
        except Exception as exc:
            raise self._classify(exc) from exc
        usage_md = getattr(result, "usage_metadata", None) or {}
        usage = Usage(usage_md.get("input_tokens", 0),
                      usage_md.get("output_tokens", 0))
        content = result.content if isinstance(result.content, str) \
            else json.dumps(result.content, default=str)
        try:
            raw = result.model_dump()
        except Exception:
            raw = {"content": content}
        meta = getattr(result, "response_metadata", {}) or {}
        return ModelResponse(text=content, raw=raw, usage=usage,
                             finish_reason=meta.get("finish_reason", "stop"))

    def estimate_cost(self, model: str, usage: Usage) -> float | None:
        return None   # provider-agnostic; use cost_per_token config if needed


class ModelRouter:
    """Resolves 'provider/model' strings, retries per §5.3, delegates.

    Built-in adapters (mock, ollama, openai, anthropic) are tried first;
    anything else falls through to the LangChain universal adapter.
    All knobs come from llmsmith.yaml (settings.providers)."""

    def __init__(self, config: dict | None = None):
        from llmsmith.settings import get_settings
        p = get_settings().providers
        cfg = config or {}
        self._adapters = {
            "mock": MockAdapter(),
            "ollama": OllamaAdapter(cfg.get("ollama_url", p.ollama_url)),
            "openai": OpenAIAdapter(api_key=p.openai.resolve_key() or None,
                                    base_url=p.openai.base_url or "https://api.openai.com/v1"),
            "anthropic": AnthropicAdapter(api_key=p.anthropic.resolve_key() or None),
        }
        self.max_retries = int(cfg.get("max_retries", p.max_retries))
        self._backoff_cap = p.backoff_cap_s
        self._sem = asyncio.Semaphore(int(cfg.get("max_concurrent_calls",
                                                  p.max_concurrent_calls)))
        self._lc: LangChainAdapter | None = None   # lazy universal fallback

    def resolve(self, model: str):
        provider, _, name = model.partition("/")
        if not name:
            provider, name = "mock", model
        if provider in self._adapters:
            return self._adapters[provider], name
        # unknown prefix → LangChain fallback; init_chat_model wants
        # 'provider:model' (e.g. 'groq/llama-3.3-70b' -> 'groq:llama-3.3-70b')
        if self._lc is None:
            self._lc = LangChainAdapter()
        return self._lc, f"{provider}:{name}"

    async def call(self, messages: list[dict], model: str, *, seed: int | None = None,
                   temperature: float | None = None, max_tokens: int | None = None,
                   purpose: str = "trial", **kw) -> ModelResponse:
        adapter, name = self.resolve(model)
        last: Exception | None = None
        async with self._sem:
            for attempt in range(self.max_retries):
                t0 = monotonic_ns()
                try:
                    resp = await adapter.call(messages, name, seed=seed,
                                              temperature=temperature,
                                              max_tokens=max_tokens, **kw)
                    return resp
                except (AuthError, TerminalProviderError):
                    raise                      # retrying cannot help (§5.3)
                except (ProviderError, httpx.HTTPError, asyncio.TimeoutError) as exc:
                    last = exc
                    await asyncio.sleep(min(self._backoff_cap,
                                            (2 ** attempt) + random.random()))
        raise ProviderError(f"exhausted retries: {last!r}")

    def estimate_cost(self, model: str, usage: Usage) -> float | None:
        adapter, name = self.resolve(model)
        return adapter.estimate_cost(name, usage)
