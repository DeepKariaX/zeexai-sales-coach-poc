"""Command line (python -m sales_coach.cli <command> -h for every option):
  analyze <audio files or folders> [--stt ENGINE] [--llm PROVIDER] [--language hi-IN] [--reuse-transcript]
          [--rep REP [--date 2026-12-13T10:30]] [--tag LABEL]
  simulate [--stt ENGINE] [--llm PROVIDER] [--tag LABEL]   # stage-6 demo from config/simulation.yaml
  live <audio> [--llm PROVIDER] [--pace 1]                  # in-call mode: live checklist while the call runs
  report [--rep REP]                                        # supervisor view in the terminal
"""
import argparse
import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import yaml

from . import live, llm, pipeline, store, stt
from .config import S, path


def _print_result(r: dict) -> None:
    s, m = r["summary"], r["metrics"]
    print(f"\n=== {r['visit_id']}  ({r['audio']['duration_s']:.0f}s audio, language {r['language']['code']}) ===")
    print(f"Visit score: {s['visit_score']}   totals: {s['totals']}")
    print(f"High-priority gaps: {', '.join(s['high_priority_gaps']) or 'none'}")
    for c in r["checklist"]:
        flag = "  [REVIEW: " + c["review_reason"] + "]" if c["needs_review"] else ""
        print(f"  {c['status']:<15} {c['priority']:<6} {c['label']}{flag}")
    print("Coaching:")
    for rec in r["coaching"]["recommendations"]:
        flag = "  [REVIEW]" if rec["needs_review"] else ""
        print(f"  - ({rec['priority']}) {rec['recommendation']}{flag}\n      ask: {rec['suggested_question']}")
    g = r["grounding"]
    print(f"Evidence verified: {g['evidence_verified']}/{g['evidence_total']}")
    print(f"Timing: {m['timings_s']}  end-to-end {m['end_to_end_s']}s  RTF {m['rtf_end_to_end']}")
    print(f"Cost: ${m['cost_usd']['total']:.4f}  (${m['cost_usd']['per_audio_minute']:.4f}/audio-min)")


def visit_time(s: str) -> str:
    """ISO date or date-time, normalised so visits sort correctly as text; anything else is rejected."""
    try:
        return date.fromisoformat(s).isoformat() if len(s) == 10 else datetime.fromisoformat(s).isoformat(timespec="minutes")
    except ValueError:
        raise argparse.ArgumentTypeError(f"not an ISO date or date-time: {s!r} (e.g. 2026-12-13 or 2026-12-13T10:30)")


def _stage_printer(name, state, secs):
    if state == "done":
        print(f"  [{name}] {secs:.2f}s", flush=True)


def cmd_analyze(a) -> int:
    con = store.connect() if a.rep else None
    failed = 0
    files = [f for p in a.audio for f in (sorted(x for x in p.iterdir() if x.suffix.lower() in S["audio"]["allowed_ext"])
                                          if p.is_dir() else [p])]
    for f in files:
        print(f"Processing {f} ...", flush=True)
        try:
            r = pipeline.run(f, a.stt, a.llm, a.language, a.reuse_transcript, on_stage=_stage_printer, tag=a.tag or "")
        except Exception as e:  # keep going on batch runs; report the failure
            print(f"  FAILED: {type(e).__name__}: {e}", file=sys.stderr)
            failed += 1
            continue
        _print_result(r)
        if con:
            ev = store.save_visit(con, r, a.rep, a.date or datetime.now().isoformat(timespec="minutes"))
            print(f"Saved for {a.rep}; follow-up evaluations: {json.dumps(ev, ensure_ascii=False)}")
    return 1 if failed else 0


def cmd_simulate(a) -> int:
    plan = yaml.safe_load(path("simulation").read_text(encoding="utf-8"))
    stt, llm = a.stt or S["stt"]["engine"], a.llm or S["llm"]["provider"]
    con = store.connect()
    with con:  # rebuild simulated data from scratch; children before parents
        sim = "SELECT visit_id FROM visits WHERE simulated=1"
        con.execute(f"DELETE FROM checklist_results WHERE visit_id IN ({sim})")
        con.execute(f"DELETE FROM recommendations WHERE visit_id IN ({sim})")
        con.execute("DELETE FROM visits WHERE simulated=1")
    start = date.fromisoformat(str(plan["start_date"]))
    for rep, spec in plan["reps"].items():
        for n, stem in enumerate(spec["visits"]):
            suffix = f"_{a.tag}" if a.tag else ""
            f = path("outputs") / stem / f"result_{stt}_{llm}{suffix}.json"
            if not f.exists():
                print(f"  skip {stem}: no result {f.name}; run analyze first")
                continue
            r = json.loads(f.read_text(encoding="utf-8"))
            d = (start + timedelta(days=n * plan["interval_days"])).isoformat()
            ev = store.save_visit(con, r, rep, d, spec.get("retailer"), simulated=True)
            print(f"{rep} {d} {stem}: score {r['summary']['visit_score']}, follow-ups "
                  f"{[e['item_id'] + '=' + e['outcome'] for e in ev]}")
    print(f"\n{plan['label']}")
    return 0


def cmd_live(a) -> int:
    def show(u):
        print(f"[{u['call_time_s']:6.1f}s / {u['duration_s']:.0f}s] covered {u['covered']}/{u['total']}  "
              f"open high-priority: {', '.join(u['open_high_priority']) or 'none'}  (lag {u['lag_s']}s)", flush=True)
        if u["ask_now"]:
            print(f"    ask now -> {u['ask_now']['item']}: {u['ask_now']['question']}", flush=True)
    r = live.run_live(a.audio, a.llm, a.language, a.pace, on_update=show)
    m = r["metrics"]
    print(f"\nFeedback ready {m['feedback_after_hang_up_s']}s after the call ended. Transcript delay mean "
          f"{m['stt_lag_s_mean']}s; checklist lag mean {m['lag_s_mean']}s, max {m['lag_s_max']}s ({m['utterances']} "
          f"utterances, {m['updates']} updates). Cost ${m['cost_usd']['per_audio_minute']:.4f}/audio-min")
    for w in m["warnings"]:
        print(f"  warning: {w}")
    for rec in r["coaching"]["recommendations"]:
        print(f"  - ({rec['priority']}) {rec['recommendation']}\n      ask: {rec['suggested_question']}")
    out = path("outputs") / r["visit_id"]
    out.mkdir(parents=True, exist_ok=True)
    (out / f"live_{r['metrics']['llm_usage'][0]['provider']}.json").write_text(
        json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


def cmd_report(a) -> int:
    con = store.connect()
    for rep in [a.rep] if a.rep else store.reps(con):
        rpt = store.rep_report(con, rep)
        tag = " [SIMULATED]" if rpt["simulated"] else ""
        print(f"\n### {rep}{tag}")
        print("Scores:", [(v["visit_date"], v["score"]) for v in rpt["visits"]])
        ad = rpt["adoption_rate"]
        print(f"Feedback adoption: {'n/a' if ad is None else f'{ad:.0%}'}  {rpt['follow_up_counts']}")
        print("Repeated gaps:", [g["item_id"] for g in rpt["repeated_gaps"]] or "none")
        for al in rpt["alerts"]:
            print(f"  ALERT {al['type']}: {al['message']} -> {al['suggested_action']}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="sales_coach")
    sub = p.add_subparsers(dest="cmd", required=True)
    an = sub.add_parser("analyze")
    an.add_argument("audio", nargs="+", type=Path)
    an.add_argument("--stt", choices=list(stt.ENGINES))
    an.add_argument("--llm", choices=list(llm.PROVIDERS))
    an.add_argument("--language", help="BCP-47 code, e.g. hi-IN; omit to auto-detect")
    an.add_argument("--reuse-transcript", action="store_true", help="skip STT if a cached transcript exists")
    an.add_argument("--rep", help="store the visit against this representative (stage 6)")
    an.add_argument("--date", type=visit_time, help="visit date or date-time, ISO format (default: now)")
    an.add_argument("--tag", help="experiment label; kept in the output file name and in eval run names")
    sm = sub.add_parser("simulate")
    sm.add_argument("--stt", choices=list(stt.ENGINES))
    sm.add_argument("--llm", choices=list(llm.PROVIDERS))
    sm.add_argument("--tag", help="use the results of a tagged analyze run")
    lv = sub.add_parser("live", help="simulate a live call: streaming transcription (Sarvam realtime WebSocket) and in-call checklist")
    lv.add_argument("audio", type=Path)
    lv.add_argument("--llm", choices=list(llm.PROVIDERS))
    lv.add_argument("--language")
    lv.add_argument("--pace", type=float, default=1.0, help="1 = real time, 2 = twice as fast, 0 = no waiting")
    rp = sub.add_parser("report")
    rp.add_argument("--rep")
    a = p.parse_args(argv)
    return {"analyze": cmd_analyze, "simulate": cmd_simulate, "live": cmd_live, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
