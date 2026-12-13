"""Anti-fabrication layer + deterministic scoring.
Every quote the LLM cites is fuzzy-matched against the transcript. Claims that cannot be traced are
downgraded or flagged `needs_review`; scores are computed in code, never by the LLM."""
import unicodedata

from rapidfuzz import fuzz

from .config import S

G = S["grounding"]


def norm(s: str) -> str:
    """Lowercase, drop punctuation/symbols, keep Indic combining marks (str.isalnum would strip matras)."""
    s = unicodedata.normalize("NFC", (s or "").lower())
    s = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in s)
    return " ".join(s.split())


def _score(q: str, text: str) -> float:
    if len(q) < G["exact_match_below_chars"]:  # fuzzy matching would accept almost any very short quote
        return 100.0 if q in text else 0.0
    return fuzz.partial_ratio(q, text)


def verify(ev, segments: list[dict], by_id: dict) -> dict:
    """Return evidence enriched with verified/score/speaker/time. Re-anchors to the right segment if the id is off."""
    ev = ev if isinstance(ev, dict) else ev.model_dump()
    q = norm(ev["quote"])
    out = {"segment_id": ev["segment_id"], "quote": ev["quote"], "verified": False, "match_score": 0.0,
           "re_anchored": False}
    if not q:
        return out
    idx = {s["id"]: i for i, s in enumerate(segments)}
    candidates = []
    if ev["segment_id"] in by_id:  # cited segment, also allowing the quote to run into a neighbour
        i = idx[ev["segment_id"]]
        window = " ".join(norm(s["text"]) for s in segments[max(0, i - 1): i + 2])
        candidates.append((max(_score(q, norm(segments[i]["text"])), _score(q, window) - G["neighbour_window_penalty"]),
                           segments[i], False))
    best = max(segments, key=lambda s: _score(q, norm(s["text"])), default=None)
    if best is not None:
        candidates.append((_score(q, norm(best["text"])), best, best["id"] != ev["segment_id"]))
    score, seg, moved = max(candidates, key=lambda c: (c[0], not c[2]))
    out["match_score"] = round(score, 1)
    if score >= G["match_threshold"]:
        out.update(verified=True, segment_id=seg["id"], re_anchored=moved, speaker=seg["speaker"],
                   start=seg["start"], end=seg["end"], segment_flags=seg["flags"])
    return out


def ground(analysis, segments: list[dict], cfg: dict) -> dict:
    by_id = {s["id"]: s for s in segments}
    a = analysis.model_dump()
    items = {i["id"]: i for i in cfg["items"]}
    weights = cfg["priority_weights"]

    checklist, seen = [], set()
    for c in a["checklist"]:
        if c["item_id"] not in items or c["item_id"] in seen:
            continue
        seen.add(c["item_id"])
        c["evidence"] = [verify(e, segments, by_id) for e in c["evidence"]]
        good = [e for e in c["evidence"] if e["verified"]]
        c["llm_status"], c["needs_review"], c["review_reason"] = c["status"], False, ""
        if c["status"] in ("covered", "incomplete") and not good:
            c["status"], c["needs_review"] = "not_applicable", True
            c["review_reason"] = f"model said '{c['llm_status']}' but no quote could be verified in the transcript"
        elif c["status"] == "covered" and all(e["segment_flags"] for e in good):
            c["needs_review"], c["review_reason"] = True, "only evidence comes from low-confidence segments"
        elif c["confidence"] == "low":
            c["needs_review"], c["review_reason"] = True, "model confidence low"
        checklist.append(c)
    for iid in items:  # the model must assess every item; a silent skip becomes an explicit flag
        if iid not in seen:
            checklist.append({"item_id": iid, "status": "not_applicable", "llm_status": None, "rationale": "",
                              "retailer_response": "", "evidence": [], "confidence": "low",
                              "needs_review": True, "review_reason": "model did not assess this item"})
    order = list(items)
    checklist.sort(key=lambda c: order.index(c["item_id"]))
    for c in checklist:
        c["label"], c["priority"] = items[c["item_id"]]["label"], items[c["item_id"]]["priority"]

    for f in a["facts"]:
        f["evidence"] = [verify(e, segments, by_id) for e in f["evidence"]]
        f["verified"] = any(e["verified"] for e in f["evidence"])
    for qa in a["questions"]:
        qa["question_evidence"] = verify(qa["question_evidence"], segments, by_id)
        qa["answer_evidence"] = [verify(e, segments, by_id) for e in qa["answer_evidence"]]
        qa["verified"] = qa["question_evidence"]["verified"]

    # ---- deterministic scoring ----
    totals = {s: sum(c["status"] == s for c in checklist) for s in ("covered", "incomplete", "missed", "not_applicable")}
    applicable = [c for c in checklist if c["status"] != "not_applicable"]
    wsum = sum(weights[c["priority"]] for c in applicable)
    credit = G["status_credit"]
    score = round(100 * sum(weights[c["priority"]] * credit[c["status"]] for c in applicable) / wsum, 1) if wsum else None
    high_gaps = [c["item_id"] for c in checklist if c["priority"] == "high" and c["status"] in ("missed", "incomplete")]

    roles = {r["speaker"]: r["role"] for r in a["speaker_roles"]}
    talk = {}
    for s in segments:
        talk[roles.get(s["speaker"], "unknown")] = talk.get(roles.get(s["speaker"], "unknown"), 0) + s["end"] - s["start"]
    total_talk = sum(talk.values()) or 1
    all_ev = ([e for c in checklist for e in c["evidence"]] + [e for f in a["facts"] for e in f["evidence"]]
              + [qa["question_evidence"] for qa in a["questions"]])

    return {
        "language_observed": a["language_observed"],
        "speaker_roles": a["speaker_roles"],
        "visit_summary": a["visit_summary"],
        "questions": a["questions"],
        "facts": a["facts"],
        "checklist": checklist,
        "summary": {
            "visit_score": score,
            "totals": totals,
            "high_priority_gaps": high_gaps,
            "items_needing_review": [c["item_id"] for c in checklist if c["needs_review"]],
            "rep_questions": sum(q["asked_by"] == "sales_rep" for q in a["questions"]),
            "talk_share": {k: round(v / total_talk, 2) for k, v in talk.items()},
        },
        "grounding": {
            "evidence_total": len(all_ev),
            "evidence_verified": sum(e["verified"] for e in all_ev),
            "evidence_re_anchored": sum(e["re_anchored"] for e in all_ev),
            "facts_unverified": sum(not f["verified"] for f in a["facts"]),
        },
    }


def ground_coaching(coaching, segments: list[dict], grounded: dict) -> dict:
    by_id = {s["id"]: s for s in segments}
    status = {c["item_id"]: c["status"] for c in grounded["checklist"]}
    c = coaching.model_dump()
    for r in c["recommendations"]:
        r["evidence"] = [verify(e, segments, by_id) for e in r["evidence"]]
        r["needs_review"], r["review_reason"] = False, ""
        if r["basis"] == "evidence" and not any(e["verified"] for e in r["evidence"]):
            r["basis"], r["needs_review"], r["review_reason"] = "inference", True, "cited evidence could not be verified"
        elif r["basis"] == "inference":
            r["needs_review"], r["review_reason"] = True, "relies on inference beyond the transcript"
        if status.get(r["checklist_item_id"]) not in ("missed", "incomplete"):
            r["needs_review"] = True
            r["review_reason"] = (r["review_reason"] + "; " if r["review_reason"] else "") + \
                f"linked item status is '{status.get(r['checklist_item_id'])}', not a gap"
    for s in c["strengths"]:
        s["evidence"] = [verify(e, segments, by_id) for e in s["evidence"]]
        s["verified"] = any(e["verified"] for e in s["evidence"])
    c["strengths"] = [s for s in c["strengths"] if s["verified"]]  # unverified praise is just noise
    ev = [e for r in c["recommendations"] for e in r["evidence"]]
    c["grounding"] = {"recommendations": len(c["recommendations"]),
                      "recommendations_evidence_backed": sum(r["basis"] == "evidence" and not r["needs_review"]
                                                             for r in c["recommendations"]),
                      "recommendations_needing_review": sum(r["needs_review"] for r in c["recommendations"]),
                      "evidence_total": len(ev), "evidence_verified": sum(e["verified"] for e in ev)}
    return c
