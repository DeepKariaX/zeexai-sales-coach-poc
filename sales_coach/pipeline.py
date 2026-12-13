"""End-to-end orchestration with per-stage timing and cost accounting."""
import json
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from . import analysis, audio, grounding, stt
from .config import S, load_checklist, path


class Timer:
    def __init__(self, on_stage=None):
        self.timings, self.on_stage = {}, on_stage or (lambda *a: None)

    def run(self, name, fn, *args, **kwargs):
        self.on_stage(name, "start", None)
        t0 = time.perf_counter()
        out = fn(*args, **kwargs)
        self.timings[name] = round(time.perf_counter() - t0, 2)
        self.on_stage(name, "done", self.timings[name])
        return out


def run(audio_path, stt_engine: str | None = None, llm_provider: str | None = None, language: str | None = None,
        reuse_transcript: bool = False, on_stage=None, out_root: Path | None = None, tag: str = "") -> dict:
    """audio file -> structured, evidence-verified visit report (also written to outputs/)."""
    audio_path = Path(audio_path)
    stt_engine = stt_engine or S["stt"]["engine"]
    llm_provider = llm_provider or S["llm"]["provider"]
    cfg = load_checklist()
    out_dir = (out_root or path("outputs")) / audio_path.stem
    suffix = f"_{tag}" if tag else ""
    transcript_cache = out_dir / f"transcript_{stt_engine}{suffix}.json"
    t = Timer(on_stage)
    t_start = time.perf_counter()

    info = t.run("validate", audio.probe, audio_path)
    info["quality"] = t.run("quality_check", audio.quality, audio_path, info["duration_s"])
    tr = json.loads(transcript_cache.read_text(encoding="utf-8")) if reuse_transcript and transcript_cache.exists() else None
    if tr and tr.get("audio_sha256") != info["sha256"]:
        tr = None  # same file name, different recording: never reuse another visit's transcript
    # the cleaned WAV is only needed for STT; a temporary folder means no extra copies of recordings are kept
    with tempfile.TemporaryDirectory() as work:
        wav = t.run("preprocess", audio.preprocess, audio_path, Path(work))
        if tr:
            tr["cached"] = True
            t.timings["speech_to_text"] = 0.0
            t.on_stage("speech_to_text", "done", 0.0)
        else:
            keyterms = list(dict.fromkeys((cfg.get("stt_keyterms") or []) + (S["stt"]["keyterms_extra"] or [])))
            tr = t.run("speech_to_text", stt.ENGINES[stt_engine], wav, language, keyterms)
            tr["cost_usd"] = stt.stt_cost_usd(tr, info["duration_s"])
            tr["audio_sha256"] = info["sha256"]
            out_dir.mkdir(parents=True, exist_ok=True)
            transcript_cache.write_text(json.dumps(tr, ensure_ascii=False, indent=1), encoding="utf-8")
    segments = tr["segments"]
    if not segments:
        raise RuntimeError("speech-to-text returned no speech; check audio quality")

    an, an_usage = t.run("analysis", analysis.analyse, segments, cfg, llm_provider)
    grounded = t.run("evidence_verification", grounding.ground, an, segments, cfg)
    co, co_usage = t.run("coaching", analysis.coach, segments, cfg, grounded, llm_provider)
    coaching = grounding.ground_coaching(co, segments, grounded)

    total = round(time.perf_counter() - t_start, 2)
    dur = info["duration_s"]
    stt_cost = 0.0 if tr.get("cached") else tr["cost_usd"]
    llm_cost = an_usage["cost_usd"] + co_usage["cost_usd"]
    result = {
        "visit_id": f"{audio_path.stem}",
        "processed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": {"stt_engine": stt_engine, "stt_model": tr["model"], "llm_provider": llm_provider,
                   "llm_model": an_usage["model"], "checklist": cfg["name"], "tag": tag,
                   "settings_overrides": os.getenv("SETTINGS_OVERRIDES", "")},
        "audio": info,
        "language": {"code": tr["language_code"], "probability": tr.get("language_probability"),
                     "source": tr["language_source"], "observed": grounded["language_observed"]},
        "transcript": {"segments": segments, "cached": bool(tr.get("cached"))},
        **{k: grounded[k] for k in ("speaker_roles", "visit_summary", "summary", "checklist",
                                    "questions", "facts", "grounding")},
        "coaching": coaching,
        "metrics": {
            "timings_s": t.timings,
            "audio_to_transcript_s": t.timings["speech_to_text"] + t.timings["preprocess"],
            "end_to_end_s": total,
            "rtf_end_to_end": round(total / dur, 3),
            "rtf_stt": round(t.timings["speech_to_text"] / dur, 3) if not tr.get("cached") else None,
            "llm_usage": [an_usage, co_usage],
            "cost_usd": {"stt": round(stt_cost, 5), "llm": round(llm_cost, 5),
                         "total": round(stt_cost + llm_cost, 5),
                         "per_audio_minute": round((stt_cost + llm_cost) / (dur / 60), 5)},
        },
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"result_{stt_engine}_{llm_provider}{suffix}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    return result
