"""Stage 1a: audio validation, quality checks and preprocessing (ffmpeg/ffprobe). Limits come from settings.yaml."""
import hashlib
import json
import re
import subprocess
from pathlib import Path

from .config import S


class AudioError(ValueError):
    pass


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")


def probe(path: Path) -> dict:
    """Validate the file is real, decodable audio within limits. Raises AudioError otherwise."""
    a, path = S["audio"], Path(path)
    if not path.is_file():
        raise AudioError(f"file not found: {path}")
    if path.suffix.lower() not in a["allowed_ext"]:
        raise AudioError(f"unsupported extension {path.suffix}; allowed: {a['allowed_ext']}")
    if path.stat().st_size > a["max_bytes"]:
        raise AudioError(f"file larger than {a['max_bytes']} bytes")
    r = _run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)])
    if r.returncode != 0:
        raise AudioError(f"not decodable audio: {r.stderr.strip()[:300]}")
    info = json.loads(r.stdout)
    streams = [s for s in info.get("streams", []) if s.get("codec_type") == "audio"]
    if not streams:
        raise AudioError("no audio stream found")
    duration = float(info["format"].get("duration") or streams[0].get("duration") or 0)
    if not a["min_duration_s"] <= duration <= a["max_duration_s"]:
        raise AudioError(f"duration {duration:.1f}s outside {a['min_duration_s']}-{a['max_duration_s']}s")
    s = streams[0]
    with path.open("rb") as fh:
        sha = hashlib.file_digest(fh, "sha256").hexdigest()  # identifies the recording; file names repeat
    return {"file": path.name, "sha256": sha, "duration_s": round(duration, 2), "codec": s.get("codec_name"),
            "sample_rate": int(s.get("sample_rate", 0)), "channels": int(s.get("channels", 0)),
            "size_bytes": path.stat().st_size}


def quality(path: Path, duration_s: float) -> dict:
    """Cheap signal checks so low-quality audio is flagged instead of silently trusted."""
    q_cfg = S["audio"]["quality"]
    r = _run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-af",
              f"silencedetect=n={q_cfg['silence_threshold_db']}dB:d={q_cfg['silence_min_s']},volumedetect",
              "-f", "null", "-"])
    err = r.stderr
    mean = re.search(r"mean_volume:\s*(-?[\d.]+) dB", err)
    peak = re.search(r"max_volume:\s*(-?[\d.]+) dB", err)
    silence = sum(float(x) for x in re.findall(r"silence_duration:\s*([\d.]+)", err))
    q = {"mean_volume_db": float(mean.group(1)) if mean else None,
         "peak_volume_db": float(peak.group(1)) if peak else None,
         "silence_ratio": round(silence / duration_s, 3) if duration_s else None}
    warnings = []
    if q["mean_volume_db"] is not None and q["mean_volume_db"] < q_cfg["quiet_mean_db"]:
        warnings.append("very quiet recording: transcription may miss words")
    if q["peak_volume_db"] is not None and q["peak_volume_db"] >= q_cfg["clipping_peak_db"]:
        warnings.append("clipping detected: distorted segments possible")
    if q["silence_ratio"] is not None and q["silence_ratio"] > q_cfg["max_silence_ratio"]:
        warnings.append("recording is mostly silence")
    q["warnings"] = warnings
    return q


def preprocess(path: Path, out_dir: Path) -> Path:
    """Mono, resampled 16-bit WAV with the configured filter chain (rumble removal + loudness normalisation)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{Path(path).stem}_clean.wav"
    r = _run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(path), "-af", S["audio"]["filter"],
              "-ac", "1", "-ar", str(S["audio"]["sample_rate"]), "-c:a", "pcm_s16le", str(out)])
    if r.returncode != 0:
        raise AudioError(f"ffmpeg preprocessing failed: {r.stderr.strip()[:300]}")
    return out
