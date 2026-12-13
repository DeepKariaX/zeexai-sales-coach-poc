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


class FakeRealtime:
    """Stands in for Sarvam's realtime socket: replays SEGS as final transcripts. The second half is held back until
    the first update has been drawn, so the test sees more than one update. error= makes the server fail."""
    def __init__(self, error=None):
        import threading
        self.error, self.frames, self.ended, self.first_update = error, 0, threading.Event(), threading.Event()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.ended.set()
        self.first_update.set()

    def send_realtime_audio_input(self, m):
        self.frames += 1

    def send_realtime_end(self, m):
        self.ended.set()

    def __iter__(self):
        from types import SimpleNamespace as NS
        if self.error:
            yield NS(event="error", is_fatal=True, code=self.error, message="rejected")
            return
        for i, s in enumerate(SEGS):
            if i == len(SEGS) // 2:
                self.first_update.wait(5)
            yield NS(event="transcript.final", utterance_idx=i, text=s["text"], start_s=s["start"], end_s=s["end"],
                     language="hi-IN")
        self.ended.wait(5)
        yield NS(event="session.end")


def test_live_mocked():
    """Live mode: utterances stream in, the checklist view updates while the call runs, coaching runs at hang-up,
    and a fatal server error stops the call instead of returning a partial result."""
    from sales_coach import live, llm
    f = ROOT / "Mock call recordings" / "Mock_Call_08.m4a"
    if not f.exists():
        print("  (skip live test: mock recording not present)")
        return
    usage = {"provider": "mock", "model": "mock", "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "latency_s": 0}
    first = make_analysis([item("business_performance", "covered", [("S01", "business कैसा चल रहा है")]),
                           item("current_demand", "incomplete", [("S02", "cough syrup की demand बढ़ी है")])])
    # later re-assessments "forget" the covered item: it must stay covered, with its quote verified again
    later = make_analysis([item("business_performance", "missed", []),
                           item("current_demand", "incomplete", [("S02", "cough syrup की demand बढ़ी है")])])
    co = Coaching(overall_feedback="f", recommendations=[])
    ws, analyses = FakeRealtime(), iter([first])
    orig = live.connect, llm.generate
    live.connect = lambda language, keyterms, rate: ws
    llm.generate = lambda user, schema, system, provider=None: (next(analyses, later) if schema is Analysis else co, usage)
    seen = []
    try:
        r = live.run_live(f, "sarvam", pace=0, on_update=lambda u: (seen.append(u), ws.first_update.set()))
        live.connect = lambda language, keyterms, rate: FakeRealtime(error="invalid_subscription_key")
        try:
            live.run_live(f, "sarvam", pace=0)
            raise AssertionError("a fatal realtime error must raise")
        except RuntimeError as e:
            assert "invalid_subscription_key" in str(e), e
    finally:
        live.connect, llm.generate = orig
    m = r["metrics"]
    assert len(seen) == m["updates"] >= 2 and m["utterances"] == len(SEGS) and ws.frames > 0, m
    assert seen[-1]["covered"] == 1 and seen[-1]["utterances"] == len(SEGS)
    states = {x["item_id"]: x["state"] for x in seen[-1]["checklist"]}
    assert states["business_performance"] == "covered" and states["current_demand"] == "in_progress"
    assert seen[-1]["ask_now"]["item"] != "Business performance"  # never nudges a topic already covered
    assert r["language"]["code"] == "hi-IN" and r["coaching"] is not None
    final = {c["item_id"]: c for c in r["checklist"]}["business_performance"]
    assert final["status"] == "covered" and final["evidence"][0]["verified"], final
    assert "business_performance" not in r["summary"]["high_priority_gaps"]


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
    test_live_mocked()
    print("all offline checks passed")
