"""Benchmark report: accuracy (WER/CER, checklist accuracy, extraction P/R/F1, grounding), speed (latency
percentiles, RTF) and cost (actual per audio-minute + projections). Only measured numbers are reported; anything
without a reference is labelled "not measured".

Run:  python -m eval.evaluate          -> outputs/eval/results.md + results.json

Reference data (optional, per call) in eval/reference/:
  transcripts/<call>.txt   verbatim reference transcript (speaker prefixes like "R:" are ignored)
  labels/<call>.yaml       gold checklist statuses, entities, fact categories (see labels/README.md)
"""
import json
import re
from collections import defaultdict
from pathlib import Path

import jiwer
import numpy as np
import yaml
from rapidfuzz import fuzz

from sales_coach.config import S, path
from sales_coach.grounding import norm

GAP = {"missed", "incomplete"}
ENTITY_MATCH = S["eval"]["entity_match_threshold"]
HOURS = S["eval"]["projection_hours"]
MIN_COMPARABLE_CALLS = S["eval"]["min_comparable_calls"]


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f = 2 * p * r / (p + r) if p and r else (0.0 if p is not None and r is not None else None)
    return {"precision": p, "recall": r, "f1": f, "tp": tp, "fp": fp, "fn": fn}


def entity_match(pred: list[str], gold: list[str]):
    """Brand-level matching: token_set_ratio lets "Paracip 650" match "Paracip". Several predictions of the same
    gold brand count once (not as false positives); predictions matching no gold brand are false positives."""
    gold = [norm(x) for x in gold if x.strip()]
    used, fp = set(), 0
    for p in dict.fromkeys(norm(x) for x in pred if x.strip()):
        best = max(((max(fuzz.token_set_ratio(p, g), fuzz.ratio(p.replace(' ', ''), g.replace(' ', ''))), i)
                    for i, g in enumerate(gold)), default=(0, None))  # "omni gel" == "omnigel"
        if best[0] >= ENTITY_MATCH:
            used.add(best[1])
        else:
            fp += 1
    return len(used), fp, len(gold) - len(used)


SPEAKER_PREFIX = re.compile(r"^\s*(?:SPK_[\w?]+|Speaker\s*\d+|Rep|Retailer|R|S)\s*:\s*", re.I)


def ref_text(p: Path) -> str:
    """Reference transcript as one normalised string; '#' comment lines and speaker labels are dropped."""
    lines = p.read_text(encoding="utf-8").splitlines()
    return norm(" ".join(SPEAKER_PREFIX.sub("", ln) for ln in lines if not ln.startswith("#")))


def pct(xs, q):
    return round(float(np.percentile(xs, q)), 2) if xs else None


def fmt(x, d=3):
    return "-" if x is None else (f"{x:.{d}f}" if isinstance(x, float) else str(x))


def main():
    out_root, ref = path("outputs"), path("reference")
    results = defaultdict(dict)      # run_key -> call -> result
    transcripts = defaultdict(dict)  # engine -> call -> text
    for f in sorted(out_root.glob("*/result_*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        tag = r["config"].get("tag")
        results[f"{r['config']['stt_engine']}+{r['config']['llm_model']}" + (f"+{tag}" if tag else "")][r["visit_id"]] = r
    for f in sorted(out_root.glob("*/transcript_*.json")):
        t = json.loads(f.read_text(encoding="utf-8"))
        transcripts[f.stem.removeprefix("transcript_")][f.parent.name] = norm(" ".join(s["text"] for s in t["segments"]))

    report = {"transcription": {}, "engine_agreement": {}, "runs": {}}
    md = ["# Benchmark results", "",
          "All figures below are measured on the supplied mock recordings by `python -m eval.evaluate`. "
          "Rows marked *not measured* have no reference data.", ""]

    summary, intro_end = [], len(md)
    # ---------- transcription accuracy ----------
    md += ["## 1. Transcription accuracy (WER / CER vs reference transcripts)", ""]
    refs = {p.stem: ref_text(p) for p in sorted((ref / "transcripts").glob("*.txt"))} if (ref / "transcripts").exists() else {}
    md += ["| Engine | Calls with reference | WER | CER |", "|---|---|---|---|"]
    for eng, calls in transcripts.items():
        common = [c for c in calls if c in refs]
        if common:
            w = jiwer.wer([refs[c] for c in common], [calls[c] for c in common])
            ch = jiwer.cer([refs[c] for c in common], [calls[c] for c in common])
            report["transcription"][eng] = {"calls": common, "wer": w, "cer": ch}
            md.append(f"| {eng} | {len(common)} | {w:.3f} | {ch:.3f} |")
        else:
            md.append(f"| {eng} | 0 | not measured | not measured |")
    base = S["stt"]["engine"]
    rows = []
    for other in (e for e in transcripts if e != base and base in transcripts):
        common = [c for c in transcripts[other] if c in transcripts[base]]
        if common:
            w = jiwer.wer([transcripts[base][c] for c in common], [transcripts[other][c] for c in common])
            report["engine_agreement"][f"{base} vs {other}"] = {"calls": len(common), "wer_between": w}
            rows.append(f"| {base} vs {other} | {len(common)} | {w:.3f} |")
    if rows:
        md += ["", f"Disagreement between transcript sets, each compared with `{base}`. This shows how much they "
                   "differ. It is **not** an accuracy figure.", "", "| Pair | Calls | WER between |", "|---|---|---|", *rows]
    md.append("")

    # ---------- per-run: checklist, extraction, grounding, speed, cost ----------
    for run, calls in sorted(results.items()):
        R = {"calls": len(calls)}
        md += [f"## Run `{run}` ({len(calls)} calls)", ""]
        if len(calls) < MIN_COMPARABLE_CALLS:
            md += [f"_Only {len(calls)} calls: indicative only, not comparable with the full runs._", ""]
        # checklist + extraction vs gold labels
        gold_files = {c: ref / "labels" / f"{c}.yaml" for c in calls}
        gold = {c: yaml.safe_load(p.read_text(encoding="utf-8")) for c, p in gold_files.items() if p.exists()}
        if gold:
            correct = total = 0
            gtp = gfp = gfn = 0
            conf = defaultdict(int)
            ent = {"products": [0, 0, 0], "competitors": [0, 0, 0]}
            cat = [0, 0, 0]
            for c, g in gold.items():
                pred = {x["item_id"]: x["status"] for x in calls[c]["checklist"]}
                for iid, gs in g["checklist"].items():
                    ps = pred.get(iid, "not_applicable")
                    correct += ps == gs
                    total += 1
                    conf[(gs, ps)] += 1
                    gtp += ps in GAP and gs in GAP
                    gfp += ps in GAP and gs not in GAP
                    gfn += ps not in GAP and gs in GAP
                facts = calls[c]["facts"]
                # "products" = every brand/product named (own + competitor); "competitors" = competitor subset
                for key, cats in (("products", ("product_mention", "competitor_mention")), ("competitors", ("competitor_mention",))):
                    tp, fp, fn = entity_match([f["entity"] for f in facts if f["category"] in cats and f["verified"]],
                                              g.get("entities", {}).get(key, []))
                    ent[key] = [ent[key][0] + tp, ent[key][1] + fp, ent[key][2] + fn]
                pc = {f["category"] for f in facts if f["verified"]} - {"product_mention", "competitor_mention"}
                gc = set(g.get("fact_categories", []))
                cat = [cat[0] + len(pc & gc), cat[1] + len(pc - gc), cat[2] + len(gc - pc)]
            R["checklist_accuracy"] = correct / total
            R["gap_detection"] = prf(gtp, gfp, gfn)
            R["entities"] = {k: prf(*v) for k, v in ent.items()}
            R["fact_categories"] = prf(*cat)
            R["confusion"] = {f"{g}->{p}": n for (g, p), n in sorted(conf.items())}
            prov = defaultdict(int)
            for g in gold.values():
                prov[g.get("provenance", "unspecified")] += 1
            R["label_provenance"] = dict(prov)
            md += [f"**Accuracy vs gold labels** ({len(gold)} labelled calls, {total} checklist decisions; "
                   f"label provenance: {', '.join(f'{k}={v}' for k, v in prov.items())})", "",
                   "| Metric | Precision | Recall | F1 | Value |", "|---|---|---|---|---|",
                   f"| Checklist 4-class accuracy | | | | {R['checklist_accuracy']:.3f} |"]
            for name, v in [("Gap detection (missed/incomplete)", R["gap_detection"]),
                            ("Product / brand mentions", R["entities"]["products"]),
                            ("Competitor mentions", R["entities"]["competitors"]),
                            ("Fact categories (stock, pricing, scheme, objection, ...)", R["fact_categories"])]:
                md.append(f"| {name} | {fmt(v['precision'])} | {fmt(v['recall'])} | {fmt(v['f1'])} | "
                          f"tp={v['tp']} fp={v['fp']} fn={v['fn']} |")
            md += ["", "Confusion (gold->predicted: count): " + ", ".join(f"{k}: {v}" for k, v in R["confusion"].items()), ""]
        else:
            md += ["Checklist / extraction accuracy: *not measured* (no gold labels in eval/reference/labels).", ""]

        # grounding (no reference needed)
        ev_t = sum(r["grounding"]["evidence_total"] for r in calls.values())
        ev_v = sum(r["grounding"]["evidence_verified"] for r in calls.values())
        recs = [x for r in calls.values() for x in r["coaching"]["recommendations"]]
        rv = sum(r["coaching"]["grounding"]["evidence_verified"] for r in calls.values())
        rt = sum(r["coaching"]["grounding"]["evidence_total"] for r in calls.values())
        downgraded = sum(1 for r in calls.values() for x in r["checklist"]
                         if x.get("llm_status") and x["llm_status"] != x["status"])
        R["grounding"] = {"evidence_verified_rate": ev_v / ev_t if ev_t else None,
                          "recommendations": len(recs),
                          "recommendations_evidence_backed": sum(x["basis"] == "evidence" and not x["needs_review"] for x in recs),
                          "recommendations_needing_review": sum(x["needs_review"] for x in recs),
                          "recommendation_evidence_verified_rate": rv / rt if rt else None,
                          "checklist_statuses_downgraded": downgraded}
        g = R["grounding"]
        md += ["**Grounding (automatic, every quote fuzzy-matched against the transcript)**", "",
               f"- Analysis evidence quotes verified: {ev_v}/{ev_t} ({fmt(g['evidence_verified_rate'])})",
               f"- Recommendations: {g['recommendations']}; evidence-backed and verified: {g['recommendations_evidence_backed']}; "
               f"flagged for review: {g['recommendations_needing_review']}",
               f"- Recommendation quotes verified: {rv}/{rt} ({fmt(g['recommendation_evidence_verified_rate'])})",
               f"- Checklist statuses auto-downgraded for lack of verifiable evidence: {downgraded}"]
        usages = [u for r in calls.values() for u in r["metrics"]["llm_usage"]]
        retried = sum(u.get("attempts", 1) > 1 for u in usages)
        dropped = sum(len(u.get("dropped_invalid_items", [])) for u in usages)
        R["robustness"] = {"llm_calls": len(usages), "calls_needing_retry": retried, "invalid_items_dropped": dropped}
        md += [f"- LLM calls: {len(usages)}; needed a corrective retry: {retried}; invalid list items dropped: {dropped}", ""]

        # speed
        live = [r for r in calls.values() if not r["transcript"]["cached"]]
        stage = defaultdict(list)
        for r in calls.values():
            for k, v in r["metrics"]["timings_s"].items():
                if not (k == "speech_to_text" and r["transcript"]["cached"]):
                    stage[k].append(v)
        e2e = [r["metrics"]["end_to_end_s"] for r in live]
        a2t = [r["metrics"]["audio_to_transcript_s"] for r in live]
        rtf = [r["metrics"]["rtf_end_to_end"] for r in live]
        rtf_stt = [r["metrics"]["rtf_stt"] for r in live]
        audio_min = sum(r["audio"]["duration_s"] for r in calls.values()) / 60
        R["speed"] = {"live_runs": len(live), "audio_minutes": audio_min,
                      "end_to_end_s": {"mean": round(float(np.mean(e2e)), 2) if e2e else None, "p50": pct(e2e, 50),
                                       "p90": pct(e2e, 90), "p95": pct(e2e, 95), "max": max(e2e) if e2e else None},
                      "audio_to_transcript_s": {"mean": round(float(np.mean(a2t)), 2) if a2t else None,
                                                "p50": pct(a2t, 50), "p95": pct(a2t, 95)},
                      "rtf_end_to_end_mean": round(float(np.mean(rtf)), 3) if rtf else None,
                      "rtf_stt_mean": round(float(np.mean(rtf_stt)), 3) if rtf_stt else None,
                      "stages_mean_s": {k: round(float(np.mean(v)), 2) for k, v in stage.items()}}
        sp = R["speed"]
        md += [f"**Speed** ({len(live)} runs with live STT; {audio_min:.1f} audio-minutes; sequential, one file at a time)", "",
               "| Measure | Mean | p50 | p90 | p95 | Max |", "|---|---|---|---|---|---|",
               f"| End-to-end (s) | {fmt(sp['end_to_end_s']['mean'], 2)} | {fmt(sp['end_to_end_s']['p50'], 2)} | "
               f"{fmt(sp['end_to_end_s']['p90'], 2)} | {fmt(sp['end_to_end_s']['p95'], 2)} | {fmt(sp['end_to_end_s']['max'], 2)} |",
               f"| Audio-to-transcript (s) | {fmt(sp['audio_to_transcript_s']['mean'], 2)} | "
               f"{fmt(sp['audio_to_transcript_s']['p50'], 2)} | | {fmt(sp['audio_to_transcript_s']['p95'], 2)} | |", "",
               f"Real-time factor: STT {fmt(sp['rtf_stt_mean'])}, end-to-end {fmt(sp['rtf_end_to_end_mean'])} "
               "(processing time / audio duration; < 1 means faster than real time).", "",
               "Mean seconds per stage: " + ", ".join(f"{k} {v}" for k, v in sp["stages_mean_s"].items()), ""]
        if len(live) < 20:
            md += [f"_With n={len(live)}, p90/p95 are close to the maximum and not statistically stable._", ""]

        # cost
        stt_c = sum(r["metrics"]["cost_usd"]["stt"] for r in live)
        live_min = sum(r["audio"]["duration_s"] for r in live) / 60
        llm_c = sum(r["metrics"]["cost_usd"]["llm"] for r in calls.values())
        per_min = (stt_c / live_min if live_min else 0) + llm_c / audio_min
        R["cost"] = {"stt_usd_per_min": stt_c / live_min if live_min else None, "llm_usd_per_min": llm_c / audio_min,
                     "total_usd_per_min": per_min,
                     "projection_usd": {f"{h}_hours": round(per_min * h * 60, 2) for h in HOURS}}
        md += ["**Cost** (computed from metered token usage and audio duration x list price; see settings.yaml)", "",
               "| | USD per audio-minute | " + " | ".join(f"{h:,} audio-hours" for h in HOURS) + " |",
               "|---|---|" + "---|" * len(HOURS),
               f"| STT | {fmt(R['cost']['stt_usd_per_min'], 5)} |" + " |" * len(HOURS),
               f"| LLM (analysis + coaching) | {fmt(R['cost']['llm_usd_per_min'], 5)} |" + " |" * len(HOURS),
               f"| **Total** | **{per_min:.5f}** | " + " | ".join(f"**${per_min * h * 60:,.2f}**" for h in HOURS) + " |", "",
               "Projections are linear extrapolations of the measured per-minute cost at list prices. "
               "Volume tiers and batch discounts would lower them; see docs/ARCHITECTURE.md.", ""]
        report["runs"][run] = R
        f1 = lambda k: fmt(R["entities"][k]["f1"]) if "entities" in R else "-"
        summary.append(f"| `{run}` | {len(calls)} | {fmt(R.get('checklist_accuracy'))} | "
                       f"{fmt(R['gap_detection']['f1']) if 'gap_detection' in R else '-'} | {f1('products')} | {f1('competitors')} | "
                       f"{ev_v}/{ev_t} | {retried}/{len(usages)} | {fmt(sp['end_to_end_s']['mean'], 1)} | {per_min:.4f} |")

    md[intro_end:intro_end] = ["## Summary across runs", "",
        "| Run (STT + LLM [+ tag]) | Calls | Checklist accuracy | Gap F1 | Product F1 | Competitor F1 | "
        "Quotes verified | LLM retries | Mean end-to-end (s) | USD / audio-min |",
        "|---|---|---|---|---|---|---|---|---|---|", *summary, "",
        f"Runs with fewer than {MIN_COMPARABLE_CALLS} calls are indicative only. Accuracy is against the gold labels "
        "in eval/reference/labels; see their provenance below.", ""]
    dest = out_root / "eval"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "results.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    (dest / "results.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print(f"\nwritten: {dest / 'results.md'}")


if __name__ == "__main__":
    main()
