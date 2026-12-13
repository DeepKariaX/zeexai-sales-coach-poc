"""Streamlit demo UI.  Run:  streamlit run app.py"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from sales_coach import live, llm as llm_mod, pipeline, store, stt as stt_mod
from sales_coach.config import S, path

st.set_page_config(page_title="AI Sales Coach", layout="wide")
STATUS_ICON = {"covered": "🟢 covered", "incomplete": "🟡 incomplete", "missed": "🔴 missed",
               "not_applicable": "⚪ n/a / insufficient evidence"}
STAGE_LABEL = {"validate": "Validate audio", "quality_check": "Audio quality check", "preprocess": "Preprocess (16 kHz mono, speech normalisation)",
               "speech_to_text": "Speech-to-text + diarization", "analysis": "Conversation analysis + checklist (LLM)",
               "evidence_verification": "Evidence verification", "coaching": "Coaching recommendations (LLM)"}


def fmt_t(x):
    return f"{int(x // 60):02d}:{int(x % 60):02d}"


def evidence_md(evs, roles):
    lines = []
    for e in evs:
        if e["verified"]:
            who = roles.get(e.get("speaker"), e.get("speaker"))
            lines.append(f"- ✅ `{e['segment_id']} {fmt_t(e['start'])} {who}`: “{e['quote']}”")
        else:
            lines.append(f"- ❌ unverified (score {e['match_score']}): “{e['quote']}”")
    return "\n".join(lines) or "_no evidence cited_"


def show_result(r: dict):
    s, m = r["summary"], r["metrics"]
    roles = {x["speaker"]: x["role"] for x in r["speaker_roles"]}
    c = st.columns(7)
    c[0].metric("Visit score", f"{s['visit_score']}" if s["visit_score"] is not None else "n/a")
    c[1].metric("Covered", s["totals"]["covered"])
    c[2].metric("Incomplete", s["totals"]["incomplete"])
    c[3].metric("Missed", s["totals"]["missed"])
    c[4].metric("End-to-end", f"{m['end_to_end_s']:.1f}s")
    c[5].metric("Real-time factor", f"{m['rtf_end_to_end']:.2f}")
    c[6].metric("Cost / audio-min", f"${m['cost_usd']['per_audio_minute']:.4f}")
    if r["transcript"]["cached"]:
        st.caption("Transcript loaded from cache: speech-to-text time and cost are excluded from this run.")
    st.caption(f"Language: **{r['language']['code']}** ({r['language']['source']}; observed: {r['language']['observed']}) · "
               f"STT: {r['config']['stt_model']} · LLM: {r['config']['llm_model']} · "
               f"evidence verified {r['grounding']['evidence_verified']}/{r['grounding']['evidence_total']}")
    if r["audio"]["quality"]["warnings"]:
        st.warning("Audio quality: " + "; ".join(r["audio"]["quality"]["warnings"]))
    if s["high_priority_gaps"]:
        st.error("High-priority gaps: " + ", ".join(
            next(x["label"] for x in r["checklist"] if x["item_id"] == g) for g in s["high_priority_gaps"]))

    t1, t2, t3, t4, t5, t6 = st.tabs(["🎯 Coaching", "✅ Checklist", "🧠 Conversation intelligence",
                                      "📝 Transcript", "⏱ Timing & cost", "{ } JSON"])
    with t1:
        co = r["coaching"]
        st.markdown(f"**Overall:** {co['overall_feedback']}")
        st.markdown(f"**Visit summary:** {r['visit_summary']}")
        for rec in co["recommendations"]:
            label = next((x["label"] for x in r["checklist"] if x["item_id"] == rec["checklist_item_id"]), rec["checklist_item_id"])
            review = " · ⚠️ needs review" if rec["needs_review"] else ""
            with st.expander(f"[{rec['priority'].upper()}] {label}: {rec['recommendation']}{review}", expanded=True):
                st.markdown(f"**Observed:** {rec['observation']}")
                st.markdown(f"**Ask next visit:** {rec['suggested_question']}  \n_{rec['suggested_question_en']}_")
                st.markdown(f"**Basis:** {rec['basis']}" + (f" ({rec['review_reason']})" if rec["review_reason"] else ""))
                st.markdown(evidence_md(rec["evidence"], roles))
        if co["strengths"]:
            st.markdown("**What went well**")
            for sg in co["strengths"]:
                st.markdown(f"- {sg['text']}\n" + evidence_md(sg["evidence"], roles).replace("\n", "\n  "))
    with t2:
        for it in r["checklist"]:
            review = f" · ⚠️ {it['review_reason']}" if it["needs_review"] else ""
            with st.expander(f"{STATUS_ICON[it['status']]} · {it['label']} ({it['priority']}){review}"):
                st.markdown(f"**Rationale:** {it['rationale'] or '-'}")
                if it["retailer_response"]:
                    st.markdown(f"**Retailer said:** {it['retailer_response']}")
                st.markdown(evidence_md(it["evidence"], roles))
    with t3:
        st.markdown("**Speakers:** " + ", ".join(f"{x['speaker']} = {x['role']}" for x in r["speaker_roles"]))
        st.markdown("**Questions asked**")
        st.dataframe(pd.DataFrame([{"asked by": q["asked_by"], "question": q["question"], "answer": q["answer"] or "— unanswered",
                                    "segment": q["question_evidence"]["segment_id"], "verified": q["verified"]}
                                   for q in r["questions"]]), width="stretch", hide_index=True)
        st.markdown("**Extracted facts** (products, competitors, stock, pricing, schemes, objections, commitments, follow-ups)")
        st.dataframe(pd.DataFrame([{"category": f["category"], "entity": f["entity"], "detail": f["detail"],
                                    "speaker": f["speaker_role"], "verified": f["verified"],
                                    "evidence": " | ".join(e["quote"] for e in f["evidence"])} for f in r["facts"]]),
                     width="stretch", hide_index=True)
    with t4:
        st.dataframe(pd.DataFrame([{"id": x["id"], "time": f"{fmt_t(x['start'])}-{fmt_t(x['end'])}",
                                    "speaker": f"{x['speaker']} ({roles.get(x['speaker'], '?')})", "text": x["text"],
                                    "flags": ", ".join(x["flags"])} for x in r["transcript"]["segments"]]),
                     width="stretch", hide_index=True, height=500)
    with t5:
        st.dataframe(pd.DataFrame([{"stage": STAGE_LABEL.get(k, k), "seconds": v} for k, v in m["timings_s"].items()]),
                     hide_index=True)
        st.json({k: m[k] for k in ("audio_to_transcript_s", "end_to_end_s", "rtf_stt", "rtf_end_to_end", "cost_usd", "llm_usage")})
    with t6:
        st.download_button("Download JSON", json.dumps(r, ensure_ascii=False, indent=1), f"{r['visit_id']}.json")
        st.json(r, expanded=1)


def page_analyze():
    st.header("Analyse a field visit")
    samples = sorted(path("samples").glob("*.*")) if path("samples").exists() else []
    left, right = st.columns([2, 1])
    with left:
        src = st.radio("Audio source", ["Sample recording", "Upload"], horizontal=True)
        if src == "Upload":
            up = st.file_uploader("Recording", type=[e.lstrip(".") for e in S["audio"]["allowed_ext"]])
            audio_path = None
            if up:
                audio_path = path("outputs") / "uploads" / Path(up.name).name
                audio_path.parent.mkdir(parents=True, exist_ok=True)
                audio_path.write_bytes(up.getvalue())
        else:
            audio_path = st.selectbox("Recording", samples, format_func=lambda p: p.name) if samples else None
        if audio_path:
            st.audio(str(audio_path))
    with right:
        engines, providers = list(stt_mod.ENGINES), list(llm_mod.PROVIDERS)
        stt = st.selectbox("Speech-to-text", engines, index=engines.index(S["stt"]["engine"]))
        llm = st.selectbox("Analysis LLM", providers, index=providers.index(S["llm"]["provider"]))
        lang = st.selectbox("Language", ["auto-detect", "hi-IN", "en-IN", "ta-IN", "te-IN", "mr-IN", "gu-IN", "bn-IN"])
        reuse = st.checkbox("Reuse cached transcript if available", value=False)
        go = st.button("▶ Run pipeline", type="primary", disabled=audio_path is None)

    if go and audio_path:
        with st.status("Running pipeline…", expanded=True) as status:
            def on_stage(name, state, secs):
                if state == "done":
                    status.write(f"✔ {STAGE_LABEL.get(name, name)} — **{secs:.2f}s**")
                else:
                    status.update(label=f"{STAGE_LABEL.get(name, name)}…")
            try:
                r = pipeline.run(audio_path, stt, llm, None if lang == "auto-detect" else lang, reuse, on_stage=on_stage)
            except Exception as e:
                status.update(label="Failed", state="error")
                st.exception(e)
                return
            status.update(label=f"Done in {r['metrics']['end_to_end_s']:.1f}s "
                                f"(audio {r['audio']['duration_s']:.0f}s, RTF {r['metrics']['rtf_end_to_end']:.2f})",
                          state="complete", expanded=False)
        st.session_state["result"] = r
    elif audio_path and src != "Upload":  # an upload may share a sample's file name but not its content
        saved = sorted((path("outputs") / Path(audio_path).stem).glob(f"result_{stt}_{llm}*.json"),
                       key=lambda p: p.stat().st_mtime)
        if saved and st.button(f"Show last saved result ({saved[-1].name})"):
            st.session_state["result"] = json.loads(saved[-1].read_text(encoding="utf-8"))
    if "result" in st.session_state:
        show_result(st.session_state["result"])


LIVE_ICON = {"covered": "✅", "in_progress": "🟡", "not_yet": "⬜"}


def page_live():
    st.header("Live call: in-call coaching")
    st.caption("Simulated live call: the recording is streamed at real-time pace to Sarvam's realtime WebSocket "
               f"({S['live']['stt_model']}), as the rep's phone would send it. Each utterance is transcribed as soon "
               "as the speaker pauses, and the checklist is re-assessed and verified on the conversation so far.")
    samples = sorted(path("samples").glob("*.*")) if path("samples").exists() else []
    a, b, c = st.columns([2, 1, 1])
    audio_path = a.selectbox("Recording", samples, format_func=lambda p: p.name) if samples else None
    providers = list(llm_mod.PROVIDERS)
    prov = b.selectbox("Live LLM", providers, index=providers.index(S["live"]["llm_provider"]))
    pace = c.selectbox("Speed", [1.0, 2.0], format_func=lambda x: "real time" if x == 1 else f"{x:g}x")
    if audio_path:
        st.audio(str(audio_path))
    if not st.button("📞 Start call", type="primary", disabled=audio_path is None):
        return
    m = [col.empty() for col in st.columns(4)]  # empty() slots: each update replaces the metric, not appends
    prog = st.progress(0.0, text="Call started…")
    left, right = st.columns([3, 2])
    tr_box, cl_box = left.empty(), right.empty()
    ask_box = st.empty()

    def on_update(u):
        prog.progress(min(1.0, u["call_time_s"] / u["duration_s"]),
                      text=f"In call: {fmt_t(u['call_time_s'])} / {fmt_t(u['duration_s'])} · update lag {u['lag_s']:.1f}s")
        m[0].metric("Questions covered", f"{u['covered']} / {u['total']}")
        m[1].metric("Not yet covered", u["total"] - u["covered"])
        m[2].metric("Conversation quality so far", "n/a" if u["score_so_far"] is None else f"{u['score_so_far']:.0f}%")
        m[3].metric("High-priority gaps open", len(u["open_high_priority"]))
        tr_box.markdown("**Live transcript**\n\n" + "\n\n".join(
            f"`{fmt_t(s['start'])}` {s['text']}" for s in u["segments"][-6:]))
        cl_box.markdown("**AI analysis (live)**\n\n" + "\n".join(
            f"{LIVE_ICON[r['state']]} {r['label']} · _{r['priority']}_" for r in u["checklist"]))
        if u["ask_now"]:
            ask_box.info(f"💡 **Ask now** ({u['ask_now']['item']}): {u['ask_now']['question']}")

    try:
        r = live.run_live(audio_path, prov, None, pace, on_update=on_update)
    except Exception as e:
        st.exception(e)
        return
    mt = r["metrics"]
    prog.progress(1.0, text="Call ended")
    st.success(f"📋 Feedback ready **{mt['feedback_after_hang_up_s']:.1f} s** after the call ended · transcript "
               f"{mt['stt_lag_s_mean']:.1f} s behind speech · checklist lag mean {mt['lag_s_mean']:.1f} s, "
               f"max {mt['lag_s_max']:.1f} s · ${mt['cost_usd']['per_audio_minute']:.4f} per audio-minute")
    for w in mt["warnings"]:
        st.warning(w)
    gaps = [c["label"] for c in r["checklist"] if c["status"] in ("missed", "incomplete") and c["priority"] == "high"]
    if gaps:
        st.error("You missed (high priority): " + ", ".join(gaps))
    for rec in r["coaching"]["recommendations"]:
        st.markdown(f"- **[{rec['priority'].upper()}] {rec['recommendation']}**  \n  Ask next: {rec['suggested_question']}"
                    + (" · ⚠️ needs review" if rec["needs_review"] else ""))


def page_supervisor():
    st.header("Supervisor view: follow-up tracking and alerts")
    con = store.connect()
    reps = store.reps(con)
    if not reps:
        st.info("No visits stored yet. Run `python -m sales_coach.cli simulate` after analysing the sample calls.")
        return
    rep = st.selectbox("Representative", reps)
    rpt = store.rep_report(con, rep)
    if rpt["simulated"]:
        st.warning("SIMULATED DATA: representative ids, retailers and visit dates are fictional. "
                   "Each visit's analysis is real pipeline output for one sample recording.")
    c = st.columns(4)
    c[0].metric("Visits", len(rpt["visits"]))
    c[1].metric("Latest score", rpt["visits"][-1]["score"])
    c[2].metric("Feedback adoption", "n/a" if rpt["adoption_rate"] is None else f"{rpt['adoption_rate']:.0%}")
    c[3].metric("Open alerts", len(rpt["alerts"]))
    for a in rpt["alerts"]:
        st.error(f"**{a['type']}**: {a['message']}  \n➡ {a['suggested_action']}")
    st.subheader("Visit score trend")
    st.line_chart(pd.DataFrame(rpt["visits"]).set_index("visit_date")["score"])
    st.subheader("Checklist history (chronological)")
    st.dataframe(pd.DataFrame([{"item": v["label"], "priority": v["priority"], **{f"visit {i + 1}": s for i, s in enumerate(v["statuses"])}}
                               for v in rpt["item_history"].values()]), hide_index=True, width="stretch")
    st.subheader("Coaching recommendations and whether they were applied")
    st.dataframe(pd.DataFrame([{"given in": r["visit_id"], "date": r["visit_date"], "item": r["item_id"],
                                "recommendation": r["recommendation"], "follow-up": r["follow_up_status"],
                                "checked in": r["evaluated_in_visit"]} for r in rpt["recommendations"]]),
                 hide_index=True, width="stretch")


def page_benchmarks():
    st.header("Measured accuracy, speed and cost")
    f = path("outputs") / "eval" / "results.md"
    if f.exists():
        st.markdown(f.read_text(encoding="utf-8"))
    else:
        st.info("Run `python -m eval.evaluate` to produce benchmark results.")


PAGES = {"Analyse visit": page_analyze, "Live call": page_live, "Supervisor (stage 6)": page_supervisor,
         "Benchmarks": page_benchmarks}
PAGES[st.sidebar.radio("AI Sales Coach", list(PAGES))]()
