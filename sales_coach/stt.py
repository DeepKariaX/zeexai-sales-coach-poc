"""Stage 1b: speech-to-text with diarization. Interchangeable engines returning the same segment format:
   {"id": "S01", "speaker": "SPK_0", "start": 0.0, "end": 3.2, "text": "...", "flags": []}"""
import json
import tempfile
import time
from pathlib import Path

from .config import PROMPTS, S, SARVAM_API_KEY, sarvam_cost_per_min
from .schemas import STTResult


def _finalise(raw_segments: list[dict]) -> list[dict]:
    """Drop empty segments, flag likely-unrecognised speech, assign stable ids."""
    min_density = S["stt"]["low_density_chars_per_s"]
    out = []
    for s in raw_segments:
        text = (s["text"] or "").strip()
        if not text:
            continue
        dur = max(0.0, s["end"] - s["start"])
        flags = []
        if dur > 3 and len(text) / dur < min_density:
            flags.append("possible_unrecognised_speech")
        if "[unclear]" in text or "[overlap]" in text:
            flags.append("unclear_or_overlap")
        out.append({"speaker": s["speaker"], "start": round(s["start"], 2), "end": round(s["end"], 2),
                    "text": text, "flags": flags})
    _flag_overlaps(out)
    for i, s in enumerate(out, 1):
        s["id"] = f"S{i:02d}"
    return out


def _flag_overlaps(segs: list[dict]) -> None:
    """Overlapping speech is where diarization and ASR fail: flag time overlaps between speakers and text that
    the engine emitted twice (once per speaker), so such segments are never trusted as sole evidence."""
    from rapidfuzz import fuzz
    from .grounding import norm
    c = S["stt"]
    for i, s in enumerate(segs):
        for j in range(max(0, i - c["duplicate_lookback"]), i):
            p = segs[j]
            if (p["speaker"] != s["speaker"] and p["end"] - s["start"] > c["overlap_flag_s"]
                    and min(p["end"] - p["start"], s["end"] - s["start"]) >= c["overlap_min_segment_s"]):
                for x in (p, s):
                    if "overlap" not in x["flags"]:
                        x["flags"].append("overlap")
            a, b = norm(p["text"]), norm(s["text"])
            if min(len(a), len(b)) >= c["duplicate_min_chars"] and fuzz.partial_ratio(a, b) >= c["duplicate_ratio"]:
                for x in (p, s):
                    if "possible_duplicate" not in x["flags"]:
                        x["flags"].append("possible_duplicate")


def _speaker(sid) -> str:
    """Sarvam docs show both "0" and "SPEAKER_00" styles; normalise to SPK_0."""
    s = str(sid).replace("SPEAKER_", "")
    return f"SPK_{int(s)}" if s.isdigit() else f"SPK_{s}"


def sarvam_transcribe(wav: Path, language: str | None, keyterms: list[str] | None = None) -> dict:
    from sarvamai import SarvamAI
    if not SARVAM_API_KEY:
        raise RuntimeError("SARVAM_API_KEY is not set (.env)")
    c = S["stt"]["sarvam"]
    client = SarvamAI(api_subscription_key=SARVAM_API_KEY)
    t0 = time.perf_counter()
    extra = {"keyterms": keyterms[: c["max_keyterms"]]} if keyterms else {}
    job = client.speech_to_text_job.create_job(
        model=c["model"], mode=c["mode"], language_code=language or "unknown",
        with_diarization=True, num_speakers=S["stt"]["num_speakers"], **extra)
    job.upload_files(file_paths=[str(wav)])
    job.start()
    status = job.wait_until_complete(poll_interval=c["poll_interval_s"], timeout=c["timeout_s"])
    results = job.get_file_results()
    if results.get("failed") or not results.get("successful"):
        raise RuntimeError(f"Sarvam job {status.job_state}: {results.get('failed') or 'no output file'}")
    with tempfile.TemporaryDirectory() as tmp:
        job.download_outputs(output_dir=tmp)
        out = next(Path(tmp).glob("*.json"), None)
        if out is None:
            raise RuntimeError("Sarvam job completed but no transcript file was downloaded")
        raw = json.loads(out.read_text(encoding="utf-8"))
    latency = time.perf_counter() - t0

    entries = (raw.get("diarized_transcript") or {}).get("entries") or []
    if entries:
        segs = [{"speaker": _speaker(e.get("speaker_id", "?")),
                 "start": float(e["start_time_seconds"]), "end": float(e["end_time_seconds"]),
                 "text": e["transcript"]} for e in entries]
    else:  # diarization unavailable: keep timestamps, unknown speaker
        ts = raw.get("timestamps") or {}
        segs = [{"speaker": "SPK_?", "start": float(s), "end": float(e), "text": t}
                for t, s, e in zip(ts.get("chunks") or ts.get("words") or [],
                                   ts.get("start_time_seconds") or [], ts.get("end_time_seconds") or [])]
        if not segs and raw.get("transcript"):
            segs = [{"speaker": "SPK_?", "start": 0.0, "end": 0.0, "text": raw["transcript"]}]
    return {"engine": "sarvam", "model": f"{c['model']}/{c['mode']}",
            "language_code": raw.get("language_code") or language,
            "language_probability": raw.get("language_probability"),
            "language_source": "provided" if language else "detected",
            "segments": _finalise(segs), "latency_s": round(latency, 2), "raw": raw}


def gemini_transcribe(wav: Path, language: str | None, keyterms: list[str] | None = None) -> dict:
    from google.genai import types
    from .llm import _gemini_client, gemini_generate
    c = S["stt"]["gemini"]
    hints = []
    if language:
        hints.append(f"The dominant language is {language}.")
    if keyterms:
        hints.append("Domain vocabulary that may occur: " + ", ".join(keyterms))
    if S["stt"]["num_speakers"]:
        hints.append(f"Expected number of speakers: {S['stt']['num_speakers']}.")
    prompt = PROMPTS["stt_user"].format(hints="\n".join(hints))
    data = Path(wav).read_bytes()
    if len(data) < c["inline_max_mb"] * 1024 * 1024:
        audio = types.Part.from_bytes(data=data, mime_type="audio/wav")
    else:
        audio = _gemini_client().files.upload(file=str(wav))
    res, usage = gemini_generate([audio, prompt], STTResult, PROMPTS["stt_system"], model=c["model"],
                                 thinking_level=c["thinking_level"])
    segs = [{"speaker": s.speaker, "start": s.start_s, "end": s.end_s, "text": s.text} for s in res.segments]
    return {"engine": "gemini", "model": c["model"],
            "language_code": language or res.language_code, "language_probability": None,
            "language_source": "provided" if language else "detected",
            "segments": _finalise(segs), "latency_s": usage["latency_s"], "usage": usage}


ENGINES = {"sarvam": sarvam_transcribe, "gemini": gemini_transcribe}


def stt_cost_usd(result: dict, duration_s: float) -> float:
    if result["engine"] == "sarvam":
        return duration_s / 60 * sarvam_cost_per_min("batch_diarized")
    return result["usage"]["cost_usd"]
