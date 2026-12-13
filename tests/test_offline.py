"""Offline self-check (no API keys needed): evidence verification, scoring, follow-up tracking, audio checks.
Run:  python -m tests.test_offline"""
import tempfile
from pathlib import Path

from sales_coach import audio, grounding, store
from sales_coach.config import ROOT, load_checklist
from sales_coach.schemas import Analysis, ChecklistAssessment, Coaching, Evidence, Fact, Recommendation, SpeakerRole

CFG = load_checklist()
SEGS = [
    {"id": "S01", "speaker": "SPK_0", "start": 0.0, "end": 4.0, "text": "नमस्ते भैया, business कैसा चल रहा है?", "flags": []},
    {"id": "S02", "speaker": "SPK_1", "start": 4.0, "end": 9.0, "text": "अच्छा है, cough syrup की demand बढ़ी है।", "flags": []},
    {"id": "S03", "speaker": "SPK_0", "start": 9.0, "end": 12.0, "text": "आपके पास हमारा stock कितना है?", "flags": []},
    {"id": "S04", "speaker": "SPK_1", "start": 12.0, "end": 15.0, "text": "दो box बचे हैं।", "flags": []},
]


def item(iid, status, ev=(), conf="high"):
    return ChecklistAssessment(item_id=iid, status=status, rationale="r", retailer_response="",
                               evidence=[Evidence(segment_id=s, quote=q) for s, q in ev], confidence=conf)


def make_analysis(extra_items):
    return Analysis(language_observed="Hinglish", visit_summary="s",
                    speaker_roles=[SpeakerRole(speaker="SPK_0", role="sales_rep", reason=""),
                                   SpeakerRole(speaker="SPK_1", role="retailer", reason="")],
                    questions=[], facts=[Fact(category="demand_signal", entity="cough syrup", detail="up",
                                              speaker_role="retailer",
                                              evidence=[Evidence(segment_id="S02", quote="cough syrup की demand बढ़ी है")])],
                    checklist=extra_items)


def test_grounding_and_score():
    a = make_analysis([
        item("business_performance", "covered", [("S01", "business कैसा चल रहा है"), ("S02", "अच्छा है")]),
        item("current_demand", "covered", [("S04", "cough syrup की demand बढ़ी है")]),        # wrong id -> re-anchored
        item("stock_availability", "covered", [("S04", "दो box बचे हैं")]),
        item("competitor_activity", "covered", [("S03", "Brand X is selling much better")]),  # fabricated
        item("pricing_concerns", "missed"),
        item("order_opportunity", "missed"),
        # remaining items deliberately omitted -> must be added as not_applicable + needs_review
    ])
    g = grounding.ground(a, SEGS, CFG)
    by = {c["item_id"]: c for c in g["checklist"]}
    assert len(g["checklist"]) == len(CFG["items"])
    assert by["business_performance"]["status"] == "covered"
    ev = by["current_demand"]["evidence"][0]
    assert ev["verified"] and ev["re_anchored"] and ev["segment_id"] == "S02", ev
    comp = by["competitor_activity"]
    assert comp["status"] == "not_applicable" and comp["needs_review"] and comp["llm_status"] == "covered", comp
    assert by["product_movement"]["needs_review"] and by["product_movement"]["status"] == "not_applicable"
    # applicable: 3 high covered (w=3 each) + pricing missed (w=2) + order missed (w=3) -> 9 / 14
    assert g["summary"]["visit_score"] == round(100 * 9 / 14, 1), g["summary"]
    assert set(g["summary"]["high_priority_gaps"]) == {"order_opportunity"}
    assert g["facts"][0]["verified"]
    return g


def test_coaching_grounding(g):
    co = Coaching(overall_feedback="f", strengths=[], next_visit_focus=["order_opportunity"], recommendations=[
        Recommendation(checklist_item_id="order_opportunity", priority="high", observation="o", recommendation="ask",
                       suggested_question="q", suggested_question_en="q", basis="evidence",
                       evidence=[Evidence(segment_id="S04", quote="दो box बचे हैं")]),
        Recommendation(checklist_item_id="pricing_concerns", priority="medium", observation="o", recommendation="r",
                       suggested_question="q", suggested_question_en="q", basis="evidence",
                       evidence=[Evidence(segment_id="S01", quote="the retailer complained about margins")]),
        Recommendation(checklist_item_id="business_performance", priority="low", observation="o", recommendation="r",
                       suggested_question="q", suggested_question_en="q", basis="omission", evidence=[]),
    ])
    c = grounding.ground_coaching(co, SEGS, g)
    r0, r1, r2 = c["recommendations"]
    assert not r0["needs_review"] and r0["basis"] == "evidence"
    assert r1["needs_review"] and r1["basis"] == "inference"            # unverifiable quote
    assert r2["needs_review"] and "not a gap" in r2["review_reason"]    # item already covered


def test_store():
    base = {"coaching": {"recommendations": [{"checklist_item_id": "competitor_activity", "priority": "high",
                                              "recommendation": "ask competitors", "suggested_question_en": "q"}]}}

    def visit(vid, comp_status, score, sha=None):
        cl = [{"item_id": i["id"], "label": i["label"], "priority": i["priority"], "evidence": [],
               "status": comp_status if i["id"] == "competitor_activity" else "covered"} for i in CFG["items"]]
        return {**base, "visit_id": vid, "checklist": cl, "summary": {"visit_score": score}, "audio": {"sha256": sha}}

    with tempfile.TemporaryDirectory() as tmp:
        con = store.connect(Path(tmp) / "t.db")
        assert store.save_visit(con, visit("v1", "missed", 70), "R1", "2026-01-01") == []
        ev = store.save_visit(con, visit("v2", "incomplete", 60), "R1", "2026-01-08")
        assert [e["outcome"] for e in ev] == ["partially_implemented"]
        again = store.save_visit(con, visit("v2", "incomplete", 60), "R1", "2026-01-08")  # idempotent re-save
        assert [e["outcome"] for e in again] == ["partially_implemented"]
        store.save_visit(con, visit("v3", "missed", 40), "R1", "2026-01-15")
        rpt = store.rep_report(con, "R1")
        types = {a["type"] for a in rpt["alerts"]}
        assert "repeated_high_priority_gap" in types and "low_visit_score" in types, rpt["alerts"]
        assert rpt["follow_up_counts"]["pending"] == 1
        con.close()

        # uploads out of date order: each recommendation is still judged on the rep's next visit in time
        con = store.connect(Path(tmp) / "order.db")
        store.save_visit(con, visit("a1", "missed", 50), "R2", "2026-01-01")
        store.save_visit(con, visit("a3", "covered", 50), "R2", "2026-01-15")
        late = store.save_visit(con, visit("a2", "incomplete", 50), "R2", "2026-01-08")
        assert [(e["from_visit"], e["outcome"]) for e in late] == [("a1", "partially_implemented")], late
        judged = {r["visit_id"]: (r["follow_up_status"], r["evaluated_in_visit"]) for r in store.rep_report(con, "R2")["recommendations"]}
        assert judged == {"a1": ("partially_implemented", "a2"), "a2": ("implemented", "a3"), "a3": ("pending", None)}, judged

        # two different recordings with the same file name, from two reps: neither overwrites the other
        store.save_visit(con, visit("New Recording", "missed", 40, sha="a" * 64), "R3", "2026-01-02")
        store.save_visit(con, visit("New Recording", "covered", 80, sha="b" * 64), "R4", "2026-01-02")
        assert [len(store.rep_report(con, r)["visits"]) for r in ("R3", "R4")] == [1, 1]
        con.close()


def test_audio():
    f = ROOT / "Mock call recordings" / "Mock_Call_08.m4a"
    if not f.exists():
        print("  (skip audio test: mock recording not present)")
        return
    info = audio.probe(f)
    assert info["duration_s"] > 3 and info["channels"] >= 1
    with tempfile.TemporaryDirectory() as tmp:
        wav = audio.preprocess(f, Path(tmp))
        assert audio.probe(wav)["channels"] == 1
    try:
        audio.probe(ROOT / "config" / "checklist.yaml")
        raise AssertionError("non-audio file accepted")
    except audio.AudioError:
        pass


def test_pipeline_mocked():
    """Full pipeline + UI rendering with STT and LLM replaced by canned responses."""
    from sales_coach import llm, pipeline, stt
    f = ROOT / "Mock call recordings" / "Mock_Call_08.m4a"
    if not f.exists():
        print("  (skip pipeline test: mock recording not present)")
        return
    usage = {"provider": "mock", "model": "mock", "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "latency_s": 0}
    canned_analysis = make_analysis([item("business_performance", "covered", [("S01", "business कैसा चल रहा है")]),
                                     item("order_opportunity", "missed")])
    canned_coaching = Coaching(overall_feedback="f", strengths=[], next_visit_focus=[], recommendations=[
        Recommendation(checklist_item_id="order_opportunity", priority="high", observation="o", recommendation="ask",
                       suggested_question="q", suggested_question_en="q", basis="omission", evidence=[])])
    stt_calls = []
    fake_stt = lambda wav, lang, kt: stt_calls.append(wav) or {
        "engine": "sarvam", "model": "mock", "language_code": "hi-IN", "language_probability": 0.9,
        "language_source": "detected", "segments": [dict(s) for s in SEGS], "latency_s": 0}
    fake_gen = lambda user, schema, system, provider=None: (canned_analysis if schema is Analysis else canned_coaching, usage)
    orig = stt.ENGINES["sarvam"], llm.generate
    stt.ENGINES["sarvam"], llm.generate = fake_stt, fake_gen
    try:
        with tempfile.TemporaryDirectory() as tmp:
            r = pipeline.run(f, "sarvam", "gemini", out_root=Path(tmp))
            assert (Path(tmp) / f.stem / "result_sarvam_gemini.json").exists()
            assert not (Path(tmp) / f.stem / "work").exists()  # no copies of recordings left behind
            assert pipeline.run(f, "sarvam", "gemini", reuse_transcript=True, out_root=Path(tmp))["transcript"]["cached"]
            cache = Path(tmp) / f.stem / "transcript_sarvam.json"  # pretend the cache came from another recording
            cache.write_text(cache.read_text(encoding="utf-8").replace(r["audio"]["sha256"], "0" * 64), encoding="utf-8")
            assert not pipeline.run(f, "sarvam", "gemini", reuse_transcript=True, out_root=Path(tmp))["transcript"]["cached"]
            assert len(stt_calls) == 2, stt_calls
    finally:
        stt.ENGINES["sarvam"], llm.generate = orig
    assert r["summary"]["totals"]["covered"] == 1 and r["metrics"]["end_to_end_s"] > 0
    assert len(r["checklist"]) == len(CFG["items"])

    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
    at.session_state["result"] = r
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Visit score" == m.label for m in at.metric)


def test_salvage():
    import json
    from sales_coach.llm import _first_json_object, _salvage
    assert json.loads(_first_json_object('```json\n{"a": 1}\n``` trailing prose')) == {"a": 1}
    d = {"language_observed": "en", "speaker_roles": [], "visit_summary": "s", "questions": [],
         "facts": [{"category": "stock_info", "detail": "ok"}, {"category": "invented_category", "detail": "bad"}],
         "checklist": [{"item_id": "stock_availability", "status": "covered"}, {"item_id": "x", "status": "great"}]}
    obj, dropped = _salvage(Analysis, json.dumps(d))
    assert len(obj.facts) == 1 and len(obj.checklist) == 1 and len(dropped) == 2
    assert obj.checklist[0].confidence == "low"  # omitted field -> conservative default


if __name__ == "__main__":
    test_salvage()
    g = test_grounding_and_score()
    test_coaching_grounding(g)
    test_store()
    test_audio()
    test_pipeline_mocked()
    print("all offline checks passed")
