"""Stages 2-5: conversation intelligence + checklist assessment (LLM call 1) and coaching (LLM call 2).
Prompts live in config/prompts.yaml. The LLM proposes; grounding.py verifies every quote before anything is shown."""
import json

from . import llm
from .config import PROMPTS
from .schemas import Analysis, Coaching


def format_transcript(segments: list[dict]) -> str:
    def ts(x):
        return f"{int(x // 60):02d}:{int(x % 60):02d}"
    return "\n".join(
        f"{s['id']} | {s['speaker']} | {ts(s['start'])}-{ts(s['end'])} | {s['text']}"
        + (f"  [flags: {', '.join(s['flags'])}]" if s["flags"] else "")
        for s in segments)


def format_checklist(cfg: dict) -> str:
    return "\n".join(f"- {i['id']} | {i['label']} | priority={i['priority']} | covered when: {i['covered_when']}"
                     for i in cfg["items"])


def analyse(segments: list[dict], cfg: dict, provider: str | None = None):
    user = PROMPTS["analysis_user"].format(checklist=format_checklist(cfg), transcript=format_transcript(segments))
    return llm.generate(user, Analysis, PROMPTS["analysis_system"], provider)


def coach(segments: list[dict], cfg: dict, grounded: dict, provider: str | None = None):
    examples = {i["id"]: i["example_question"] for i in cfg["items"]}
    checklist = [{"item_id": c["item_id"], "label": c["label"], "priority": c["priority"], "status": c["status"],
                  "rationale": c["rationale"], "retailer_response": c["retailer_response"],
                  "example_question": examples[c["item_id"]]} for c in grounded["checklist"]]
    facts = [{"category": f["category"], "entity": f["entity"], "detail": f["detail"]}
             for f in grounded["facts"] if f["verified"]]
    system = PROMPTS["coaching_system"].format(max_recommendations=PROMPTS["max_recommendations"])
    user = PROMPTS["coaching_user"].format(
        checklist=json.dumps(checklist, ensure_ascii=False, indent=1),
        facts=json.dumps(facts, ensure_ascii=False, indent=1),
        roles=json.dumps(grounded["speaker_roles"], ensure_ascii=False),
        transcript=format_transcript(segments))
    return llm.generate(user, Coaching, system, provider)
