"""Run label helpers — shared by server and CLI (axiom A5: one engine)."""
from __future__ import annotations

from llmsmith.storage.models import PromptVersion, Suite


def auto_run_label(suite: Suite, pv: PromptVersion) -> str:
    """Self-describing fallback so no run is ever just a hex id:
    'json-extraction-v1 · v2 · tightened + larger model · mock/demo-70b'"""
    mc = PromptVersion.loads(pv.model_config_json) or {}
    bits = [suite.name, f"v{pv.version_number}"]
    if pv.label:
        bits.append(pv.label)
    if mc.get("model"):
        bits.append(mc["model"])
    return " · ".join(bits)
