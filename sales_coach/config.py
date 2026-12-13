"""Loads config/settings.yaml (tunables), config/prompts.yaml (LLM prompts), the checklist, and .env (secrets).
Nothing tunable is hardcoded in the code: read it from S / PROMPTS."""
import os
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

SETTINGS_PATH = Path(os.getenv("SETTINGS_PATH", ROOT / "config" / "settings.yaml"))
S = yaml.safe_load(SETTINGS_PATH.read_text(encoding="utf-8"))

# The two everyday switches can be overridden from the environment.
S["stt"]["engine"] = os.getenv("STT_ENGINE", S["stt"]["engine"])
S["llm"]["provider"] = os.getenv("LLM_PROVIDER", S["llm"]["provider"])
# Experiments: SETTINGS_OVERRIDES="llm.sarvam.reasoning_effort=medium;stt.num_speakers=3" (values parsed as YAML)
for _item in filter(None, os.getenv("SETTINGS_OVERRIDES", "").split(";")):
    _key, _val = _item.split("=", 1)
    *_parents, _leaf = _key.strip().split(".")
    _node = S
    for _p in _parents:
        _node = _node[_p]
    assert _leaf in _node, f"SETTINGS_OVERRIDES: unknown key {_key}"
    _node[_leaf] = yaml.safe_load(_val)

SARVAM_API_KEY = os.getenv("SARVAM_API_KEY", "").strip()
GEMINI_API_KEY = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()


def path(key: str) -> Path:
    p = Path(S["paths"][key])
    return p if p.is_absolute() else ROOT / p


PROMPTS = yaml.safe_load(path("prompts").read_text(encoding="utf-8"))


def sarvam_cost_per_min(kind: str = "batch_diarized") -> float:
    return S["pricing"]["sarvam_inr_per_min"][kind] / S["pricing"]["usd_inr"]


def token_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    """USD cost from the price table. A model without a price fails loudly rather than reporting $0."""
    p = S["pricing"]
    inr = {m: [x / p["usd_inr"] for x in v] for m, v in (p.get("inr_per_million_tokens") or {}).items()}
    prices = {**inr, **p["usd_per_million_tokens"]}
    if model not in prices:
        raise KeyError(f"no price for model {model!r}: add it to pricing in settings.yaml")
    pin, pout = prices[model]
    return (input_tokens * pin + output_tokens * pout) / 1e6


def load_checklist(p: Path | None = None) -> dict:
    cfg = yaml.safe_load((p or path("checklist")).read_text(encoding="utf-8"))
    ids = [i["id"] for i in cfg["items"]]
    assert len(ids) == len(set(ids)), "checklist ids must be unique"
    for item in cfg["items"]:
        assert item["priority"] in cfg["priority_weights"], f"bad priority in {item['id']}"
        for k in ("label", "covered_when", "example_question"):
            assert item.get(k), f"checklist item {item['id']} missing {k}"
    return cfg
