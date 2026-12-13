"""Live call mode (stages 1-5 during the call). The call audio is streamed to Sarvam's realtime WebSocket (saaras:v4,
codemix) at real-time pace, as the rep's phone would send it. Sarvam's voice-activity detection closes each utterance
and returns its final transcript a fraction of a second later. Whenever new utterances have arrived, the checklist
is re-assessed and verified on the conversation so far. The rep sees covered / pending items, open high-priority
gaps and the next question to ask while still in the call. At hang-up only the last analysis and the coaching call
remain, so feedback arrives seconds later. Recordings are replayed to simulate a live call.

Threads: a sender streams PCM frames, a receiver collects final transcripts, and the caller's thread runs the
analyses. Keeping the analyses on the caller's thread lets Streamlit draw the updates. Utterances that arrive while
an analysis runs are batched into the next one, so at most one analysis is in flight and the last always covers
the whole call."""
import base64
import json
import queue
import tempfile
import threading
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import analysis, audio, grounding, stt
from .config import S, SARVAM_API_KEY, load_checklist, sarvam_cost_per_min

SAMPLE_WIDTH = 2  # audio.preprocess writes 16-bit mono PCM ("linear16")


def connect(language: str | None, keyterms: list[str], sample_rate: int):
    """Context manager yielding Sarvam's realtime socket: send_realtime_audio_input / send_realtime_end, and
    iteration over server events."""
    from sarvamai import SarvamAI
    if not SARVAM_API_KEY:
        raise RuntimeError("SARVAM_API_KEY is not set (.env)")
    c = S["live"]
    return SarvamAI(api_subscription_key=SARVAM_API_KEY).speech_to_text_realtime_streaming.connect(
        language_code=language if language and language != "unknown" else "auto", model=c["stt_model"],
        mode=c["stt_mode"], encoding="linear16", sample_rate=str(sample_rate), return_timestamps="true",
        keyterms=json.dumps(keyterms[: S["stt"]["sarvam"]["max_keyterms"]]) if keyterms else None)


def _send_audio(ws, pcm: bytes, rate: int, pace: float, t0: float, stop: threading.Event, events: queue.Queue):
    """Streams the call in frames; a frame is sent only once it has been spoken (unless pace is 0)."""
    from sarvamai.types.realtime_audio_input import RealtimeAudioInput
    from sarvamai.types.realtime_end import RealtimeEnd
    frame = int(rate * S["live"]["frame_ms"] / 1000) * SAMPLE_WIDTH
    try:
        for i in range(0, len(pcm), frame):
            if stop.is_set():
                return
            chunk = pcm[i:i + frame]
            if pace:
                time.sleep(max(0.0, (i + len(chunk)) / (rate * SAMPLE_WIDTH) / pace - (time.perf_counter() - t0)))
            ws.send_realtime_audio_input(RealtimeAudioInput(audio=base64.b64encode(chunk).decode()))
        events.put(("hang_up", time.perf_counter()))
        ws.send_realtime_end(RealtimeEnd())  # the server finalises the last utterance, then ends the session
    except Exception as e:
        events.put(("error", e))


def _receive(ws, events: queue.Queue):
    try:
        for m in ws:
            ev = getattr(m, "event", None)
            if ev == "transcript.final":
                events.put(("final", m))
            elif ev == "error":
                if m.is_fatal:
                    raise RuntimeError(f"Sarvam realtime error {m.code}: {m.message}")
                events.put(("warning", f"stt {m.code}: {m.message}"))
            elif ev == "session.end":
                break
        events.put(("closed", None))
    except Exception as e:
        events.put(("error", e))


def keep_covered(an, kept: dict):
    """An item verified as covered stays covered: the words were said, so a later re-assessment cannot undo it.
    Its earlier assessment, quotes included, replaces the new one and is verified again on the full transcript
    (segment ids are stable because the transcript only grows). Score, gaps and coaching then all agree."""
    if not kept:
        return an
    return an.model_copy(update={"checklist": [c for c in an.checklist if c.item_id not in kept] + list(kept.values())})


def live_view(grounded: dict, cfg: dict) -> dict:
    """What the rep sees mid-call. 'missed' only means 'not yet': the topic can still come up."""
    items = {i["id"]: i for i in cfg["items"]}
    rows = [{"item_id": c["item_id"], "label": c["label"], "priority": c["priority"],
             "state": {"covered": "covered", "incomplete": "in_progress"}.get(c["status"], "not_yet")}
            for c in grounded["checklist"]]
    open_high = [r for r in rows if r["priority"] == "high" and r["state"] != "covered"]
    nxt = (open_high or [r for r in rows if r["state"] != "covered"] or [None])[0]
    return {"checklist": rows, "covered": sum(r["state"] == "covered" for r in rows), "total": len(rows),
            "open_high_priority": [r["label"] for r in open_high], "score_so_far": grounded["summary"]["visit_score"],
            "ask_now": {"item": nxt["label"], "question": items[nxt["item_id"]]["example_question"]} if nxt else None}


def _mean(xs):
    return round(sum(xs) / len(xs), 2) if xs else None


def run_live(audio_path, llm_provider: str | None = None, language: str | None = None, pace: float = 1.0,
             on_update=None) -> dict:
    """pace 1.0 = real time, 2.0 = twice as fast, 0 = no waiting (tests). on_update(update) after every analysis."""
    cfg, c = load_checklist(), S["live"]
    llm_provider = llm_provider or c["llm_provider"]
    info = audio.probe(audio_path)
    keyterms = list(dict.fromkeys((cfg.get("stt_keyterms") or []) + (S["stt"]["keyterms_extra"] or [])))
    with tempfile.TemporaryDirectory() as tmp:
        with wave.open(str(audio.preprocess(audio_path, Path(tmp)))) as w:
            rate, pcm = w.getframerate(), w.readframes(w.getnframes())
    duration = len(pcm) / (rate * SAMPLE_WIDTH)
    events, stop = queue.Queue(), threading.Event()
    pool = ThreadPoolExecutor(max_workers=1)  # mid-call analyses: one in flight, so the LLM is never queued up
    raw, updates, usages, warnings, stt_lags, kept = [], [], [], [], [], {}
    segs = grounded = hung_up_at = job = None
    analysed = attempted = 0  # utterances covered by the last shown / last started analysis

    def show(n, cur, an, usage):  # runs on the caller's thread, so Streamlit can draw
        nonlocal segs, grounded, analysed
        usages.append(usage)
        an = keep_covered(an, kept)
        segs, grounded, analysed = cur, grounding.ground(an, cur, cfg), n
        verified = {c["item_id"] for c in grounded["checklist"] if c["status"] == "covered"}
        kept.update({c.item_id: c for c in an.checklist if c.item_id in verified and c.item_id not in kept})
        now = time.perf_counter() - t0
        upd = {"call_time_s": round(min(duration, now * pace) if pace else raw[n - 1]["end"], 1),
               "duration_s": info["duration_s"], "utterances": n, "analysis_s": usage["latency_s"],
               # how far the checklist trails the end of the last utterance it covers
               "lag_s": round(now - raw[n - 1]["end"] / pace, 2) if pace else 0.0,
               "segments": segs, **live_view(grounded, cfg)}
        updates.append(upd)
        if on_update:
            on_update(upd)

    with connect(language, keyterms, rate) as ws:
        t0 = time.perf_counter()
        threading.Thread(target=_receive, args=(ws, events), daemon=True).start()
        threading.Thread(target=_send_audio, args=(ws, pcm, rate, pace, t0, stop, events), daemon=True).start()
        try:
            closed = False
            while not closed:
                try:
                    batch = [events.get(timeout=1.0)]
                except queue.Empty:
                    if hung_up_at and time.perf_counter() - hung_up_at > c["finalize_timeout_s"]:
                        raise TimeoutError(f"Sarvam realtime: no session end {c['finalize_timeout_s']} s after hang-up")
                    continue
                while not events.empty():  # utterances that arrived during the last analysis join the next one
                    batch.append(events.get_nowait())
                for kind, val in batch:
                    if kind == "error":
                        raise RuntimeError(f"live transcription failed: {val}") from val
                    if kind == "hang_up":
                        hung_up_at = val
                    elif kind == "closed":
                        closed = True
                    elif kind == "warning":
                        warnings.append(val)
                    elif kind == "final" and val.text.strip():
                        start = val.start_s if val.start_s is not None else (raw[-1]["end"] if raw else 0.0)
                        end = val.end_s if val.end_s is not None else min(duration, (time.perf_counter() - t0) * pace)
                        raw.append({"speaker": "SPK_?", "start": start, "end": end, "text": val.text.strip(),
                                    "language": val.language})
                        if pace:  # STT delay: final transcript received vs end of the utterance in the call
                            stt_lags.append(time.perf_counter() - t0 - end / pace)
                if job and job[2].done():
                    (n, cur, fut), job = job, None
                    try:
                        show(n, cur, *fut.result())
                    except Exception as e:  # mid-call, the next utterance retries; the final analysis must succeed
                        warnings.append(f"analysis skipped at {raw[n - 1]['end']:.0f}s: {e}")
                if not job and not closed and len(raw) > attempted:
                    # shortcut: re-analyses the whole conversation so far on every update; fine for visits of a few
                    # minutes, for hour-long calls analyse only the new segments and merge the statuses
                    cur, attempted = stt._finalise(raw), len(raw)
                    job = (attempted, cur, pool.submit(analysis.analyse, cur, cfg, llm_provider))
                    job[2].add_done_callback(lambda _: events.put(("analysed", None)))  # wakes the loop
            if hung_up_at is None:
                raise RuntimeError("Sarvam realtime ended the session before the call ended; the transcript is incomplete")
            if job and job[0] == len(raw):  # the analysis in flight already covers the whole call
                (n, cur, fut), job = job, None
                try:
                    show(n, cur, *fut.result())
                except Exception as e:
                    warnings.append(f"final analysis retried: {e}")
            if raw and analysed < len(raw):  # start the final analysis now; an out-of-date one in flight is not awaited
                cur = stt._finalise(raw)
                show(len(raw), cur, *analysis.analyse(cur, cfg, llm_provider))
        finally:
            stop.set()
            pool.shutdown(wait=False, cancel_futures=True)
    if grounded is None:
        raise RuntimeError("no speech recognised in the call")
    co, co_usage = analysis.coach(segs, cfg, grounded, llm_provider)
    usages.append(co_usage)
    feedback_after_hang_up = time.perf_counter() - hung_up_at
    if job:  # an out-of-date analysis was still running at hang-up: it was paid for, so count it
        try:
            usages.append(job[2].result(timeout=c["finalize_timeout_s"])[1])
        except Exception:
            pass
    stt_cost = duration / 60 * sarvam_cost_per_min("realtime")
    llm_cost = sum(u["cost_usd"] for u in usages)
    langs = [s["language"] for s in raw if s.get("language")]
    return {"visit_id": Path(audio_path).stem, "mode": "live", "audio": info, "updates": updates,
            "language": {"code": language or (max(set(langs), key=langs.count) if langs else None),
                         "source": "user" if language else "sarvam_realtime_auto"},
            "checklist": grounded["checklist"], "summary": grounded["summary"], "facts": grounded["facts"],
            "coaching": grounding.ground_coaching(co, segs, grounded),
            "metrics": {"transport": "sarvam_realtime_websocket", "stt_model": c["stt_model"], "pace": pace,
                        "utterances": len(raw), "updates": len(updates), "warnings": warnings,
                        "stt_lag_s_mean": _mean(stt_lags), "stt_lag_s_max": round(max(stt_lags), 2) if stt_lags else None,
                        "lag_s_mean": _mean([u["lag_s"] for u in updates]),
                        "lag_s_max": max(u["lag_s"] for u in updates),
                        "feedback_after_hang_up_s": round(feedback_after_hang_up, 2),
                        "llm_usage": usages,
                        "cost_usd": {"stt": round(stt_cost, 5), "llm": round(llm_cost, 5),
                                     "per_audio_minute": round((stt_cost + llm_cost) / (duration / 60), 5)}}}
