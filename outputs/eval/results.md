# Benchmark results

All figures below are measured on the supplied mock recordings by `python -m eval.evaluate`. Rows marked *not measured* have no reference data.

## Summary across runs

| Run (STT + LLM [+ tag]) | Calls | Checklist accuracy | Gap F1 | Product F1 | Competitor F1 | Quotes verified | LLM retries | Mean end-to-end (s) | USD / audio-min |
|---|---|---|---|---|---|---|---|---|---|
| `gemini+gemini-3.8-flash` | 2 | 0.900 | 0.957 | 0.667 | 0.000 | 50/50 | 0/4 | 97.8 | 0.0134 |
| `sarvam+gemini-3.6-flash+flash36` | 10 | 0.880 | 0.926 | 0.723 | 0.778 | 231/231 | 0/20 | 28.8 | 0.0182 |
| `sarvam+gemini-3.8-flash` | 2 | 1.000 | 1.000 | 0.571 | - | 48/48 | 0/4 | 80.7 | 0.0183 |
| `sarvam+sarvam-105b` | 10 | 0.720 | 0.830 | 0.431 | 0.308 | 213/214 | 7/20 | 18.3 | 0.0083 |
| `sarvam+sarvam-105b+catalog` | 10 | 0.690 | 0.819 | 0.625 | 0.143 | 217/221 | 5/20 | 17.4 | 0.0082 |

Runs with fewer than 5 calls are indicative only. Accuracy is against the gold labels in eval/reference/labels; see their provenance below.

## 1. Transcription accuracy (WER / CER vs reference transcripts)

| Engine | Calls with reference | WER | CER |
|---|---|---|---|
| gemini | 0 | not measured | not measured |
| sarvam | 0 | not measured | not measured |
| sarvam_catalog | 0 | not measured | not measured |
| sarvam_flash36 | 0 | not measured | not measured |

Disagreement between transcript sets, each compared with `sarvam`. This shows how much they differ. It is **not** an accuracy figure.

| Pair | Calls | WER between |
|---|---|---|
| sarvam vs gemini | 3 | 0.209 |
| sarvam vs sarvam_catalog | 10 | 0.032 |
| sarvam vs sarvam_flash36 | 10 | 0.001 |

## Run `gemini+gemini-3.8-flash` (2 calls)

_Only 2 calls: indicative only, not comparable with the full runs._

**Accuracy vs gold labels** (2 labelled calls, 20 checklist decisions; label provenance: draft-ai-from-transcript=2)

| Metric | Precision | Recall | F1 | Value |
|---|---|---|---|---|
| Checklist 4-class accuracy | | | | 0.900 |
| Gap detection (missed/incomplete) | 1.000 | 0.917 | 0.957 | tp=11 fp=0 fn=1 |
| Product / brand mentions | 0.667 | 0.667 | 0.667 | tp=2 fp=1 fn=1 |
| Competitor mentions | 0.000 | 0.000 | 0.000 | tp=0 fp=1 fn=1 |
| Fact categories (stock, pricing, scheme, objection, ...) | 1.000 | 0.727 | 0.842 | tp=8 fp=0 fn=3 |

Confusion (gold->predicted: count): covered->covered: 6, covered->not_applicable: 1, incomplete->covered: 1, incomplete->incomplete: 3, missed->missed: 8, not_applicable->not_applicable: 1

**Grounding (automatic, every quote fuzzy-matched against the transcript)**

- Analysis evidence quotes verified: 50/50 (1.000)
- Recommendations: 11; evidence-backed and verified: 6; flagged for review: 0
- Recommendation quotes verified: 6/6 (1.000)
- Checklist statuses auto-downgraded for lack of verifiable evidence: 0
- LLM calls: 4; needed a corrective retry: 0; invalid list items dropped: 0

**Speed** (2 runs with live STT; 4.4 audio-minutes; sequential, one file at a time)

| Measure | Mean | p50 | p90 | p95 | Max |
|---|---|---|---|---|---|
| End-to-end (s) | 97.76 | 97.76 | 100.30 | 100.62 | 100.94 |
| Audio-to-transcript (s) | 28.37 | 28.37 | | 30.57 | |

Real-time factor: STT 0.211, end-to-end 0.746 (processing time / audio duration; < 1 means faster than real time).

Mean seconds per stage: validate 0.04, quality_check 0.22, preprocess 0.45, speech_to_text 27.92, analysis 36.45, evidence_verification 0.01, coaching 32.66

_With n=2, p90/p95 are close to the maximum and not statistically stable._

**Cost** (computed from metered token usage and audio duration x list price; see settings.yaml)

| | USD per audio-minute | 1,000 audio-hours | 10,000 audio-hours |
|---|---|---|---|
| STT | 0.00353 | | |
| LLM (analysis + coaching) | 0.00984 | | |
| **Total** | **0.01336** | **$801.90** | **$8,018.96** |

Projections are linear extrapolations of the measured per-minute cost at list prices. Volume tiers and batch discounts would lower them; see docs/ARCHITECTURE.md.

## Run `sarvam+gemini-3.6-flash+flash36` (10 calls)

**Accuracy vs gold labels** (10 labelled calls, 100 checklist decisions; label provenance: draft-ai-from-transcript=10)

| Metric | Precision | Recall | F1 | Value |
|---|---|---|---|---|
| Checklist 4-class accuracy | | | | 0.880 |
| Gap detection (missed/incomplete) | 1.000 | 0.862 | 0.926 | tp=50 fp=0 fn=8 |
| Product / brand mentions | 0.680 | 0.773 | 0.723 | tp=17 fp=8 fn=5 |
| Competitor mentions | 0.700 | 0.875 | 0.778 | tp=7 fp=3 fn=1 |
| Fact categories (stock, pricing, scheme, objection, ...) | 0.973 | 0.750 | 0.847 | tp=36 fp=1 fn=12 |

Confusion (gold->predicted: count): covered->covered: 34, covered->not_applicable: 1, incomplete->covered: 8, incomplete->incomplete: 6, incomplete->missed: 3, missed->missed: 41, not_applicable->not_applicable: 7

**Grounding (automatic, every quote fuzzy-matched against the transcript)**

- Analysis evidence quotes verified: 231/231 (1.000)
- Recommendations: 48; evidence-backed and verified: 31; flagged for review: 0
- Recommendation quotes verified: 36/36 (1.000)
- Checklist statuses auto-downgraded for lack of verifiable evidence: 0
- LLM calls: 20; needed a corrective retry: 0; invalid list items dropped: 0

**Speed** (10 runs with live STT; 17.6 audio-minutes; sequential, one file at a time)

| Measure | Mean | p50 | p90 | p95 | Max |
|---|---|---|---|---|---|
| End-to-end (s) | 28.78 | 28.40 | 32.61 | 33.72 | 34.82 |
| Audio-to-transcript (s) | 7.19 | 7.07 | | 7.76 | |

Real-time factor: STT 0.069, end-to-end 0.292 (processing time / audio duration; < 1 means faster than real time).

Mean seconds per stage: validate 0.05, quality_check 0.18, preprocess 0.35, speech_to_text 6.84, analysis 13.82, evidence_verification 0.01, coaching 7.51

_With n=10, p90/p95 are close to the maximum and not statistically stable._

**Cost** (computed from metered token usage and audio duration x list price; see settings.yaml)

| | USD per audio-minute | 1,000 audio-hours | 10,000 audio-hours |
|---|---|---|---|
| STT | 0.00670 | | |
| LLM (analysis + coaching) | 0.01146 | | |
| **Total** | **0.01817** | **$1,090.01** | **$10,900.10** |

Projections are linear extrapolations of the measured per-minute cost at list prices. Volume tiers and batch discounts would lower them; see docs/ARCHITECTURE.md.

## Run `sarvam+gemini-3.8-flash` (2 calls)

_Only 2 calls: indicative only, not comparable with the full runs._

**Accuracy vs gold labels** (2 labelled calls, 20 checklist decisions; label provenance: draft-ai-from-transcript=2)

| Metric | Precision | Recall | F1 | Value |
|---|---|---|---|---|
| Checklist 4-class accuracy | | | | 1.000 |
| Gap detection (missed/incomplete) | 1.000 | 1.000 | 1.000 | tp=11 fp=0 fn=0 |
| Product / brand mentions | 0.500 | 0.667 | 0.571 | tp=2 fp=2 fn=1 |
| Competitor mentions | - | - | - | tp=0 fp=0 fn=0 |
| Fact categories (stock, pricing, scheme, objection, ...) | 1.000 | 1.000 | 1.000 | tp=7 fp=0 fn=0 |

Confusion (gold->predicted: count): covered->covered: 7, incomplete->incomplete: 1, missed->missed: 10, not_applicable->not_applicable: 2

**Grounding (automatic, every quote fuzzy-matched against the transcript)**

- Analysis evidence quotes verified: 48/48 (1.000)
- Recommendations: 11; evidence-backed and verified: 7; flagged for review: 0
- Recommendation quotes verified: 8/8 (1.000)
- Checklist statuses auto-downgraded for lack of verifiable evidence: 0
- LLM calls: 4; needed a corrective retry: 0; invalid list items dropped: 0

**Speed** (2 runs with live STT; 3.7 audio-minutes; sequential, one file at a time)

| Measure | Mean | p50 | p90 | p95 | Max |
|---|---|---|---|---|---|
| End-to-end (s) | 80.74 | 80.74 | 83.21 | 83.52 | 83.83 |
| Audio-to-transcript (s) | 7.73 | 7.73 | | 8.08 | |

Real-time factor: STT 0.072, end-to-end 0.780 (processing time / audio duration; < 1 means faster than real time).

Mean seconds per stage: validate 0.04, quality_check 0.17, preprocess 0.38, speech_to_text 7.35, analysis 40.63, evidence_verification 0.01, coaching 32.13

_With n=2, p90/p95 are close to the maximum and not statistically stable._

**Cost** (computed from metered token usage and audio duration x list price; see settings.yaml)

| | USD per audio-minute | 1,000 audio-hours | 10,000 audio-hours |
|---|---|---|---|
| STT | 0.00670 | | |
| LLM (analysis + coaching) | 0.01160 | | |
| **Total** | **0.01831** | **$1,098.32** | **$10,983.16** |

Projections are linear extrapolations of the measured per-minute cost at list prices. Volume tiers and batch discounts would lower them; see docs/ARCHITECTURE.md.

## Run `sarvam+sarvam-105b` (10 calls)

**Accuracy vs gold labels** (10 labelled calls, 100 checklist decisions; label provenance: draft-ai-from-transcript=10)

| Metric | Precision | Recall | F1 | Value |
|---|---|---|---|---|
| Checklist 4-class accuracy | | | | 0.720 |
| Gap detection (missed/incomplete) | 0.917 | 0.759 | 0.830 | tp=44 fp=4 fn=14 |
| Product / brand mentions | 0.379 | 0.500 | 0.431 | tp=11 fp=18 fn=11 |
| Competitor mentions | 0.400 | 0.250 | 0.308 | tp=2 fp=3 fn=6 |
| Fact categories (stock, pricing, scheme, objection, ...) | 1.000 | 0.667 | 0.800 | tp=32 fp=0 fn=16 |

Confusion (gold->predicted: count): covered->covered: 29, covered->incomplete: 1, covered->missed: 3, covered->not_applicable: 2, incomplete->covered: 6, incomplete->incomplete: 5, incomplete->missed: 5, incomplete->not_applicable: 1, missed->covered: 1, missed->incomplete: 3, missed->missed: 31, missed->not_applicable: 6, not_applicable->not_applicable: 7

**Grounding (automatic, every quote fuzzy-matched against the transcript)**

- Analysis evidence quotes verified: 213/214 (0.995)
- Recommendations: 48; evidence-backed and verified: 15; flagged for review: 4
- Recommendation quotes verified: 28/28 (1.000)
- Checklist statuses auto-downgraded for lack of verifiable evidence: 1
- LLM calls: 20; needed a corrective retry: 7; invalid list items dropped: 1

**Speed** (10 runs with live STT; 17.6 audio-minutes; sequential, one file at a time)

| Measure | Mean | p50 | p90 | p95 | Max |
|---|---|---|---|---|---|
| End-to-end (s) | 18.32 | 18.52 | 19.74 | 20.48 | 21.22 |
| Audio-to-transcript (s) | 7.44 | 7.35 | | 8.02 | |

Real-time factor: STT 0.072, end-to-end 0.183 (processing time / audio duration; < 1 means faster than real time).

Mean seconds per stage: validate 0.04, quality_check 0.18, preprocess 0.36, speech_to_text 7.08, analysis 7.58, evidence_verification 0.01, coaching 3.05

_With n=10, p90/p95 are close to the maximum and not statistically stable._

**Cost** (computed from metered token usage and audio duration x list price; see settings.yaml)

| | USD per audio-minute | 1,000 audio-hours | 10,000 audio-hours |
|---|---|---|---|
| STT | 0.00670 | | |
| LLM (analysis + coaching) | 0.00160 | | |
| **Total** | **0.00830** | **$498.17** | **$4,981.69** |

Projections are linear extrapolations of the measured per-minute cost at list prices. Volume tiers and batch discounts would lower them; see docs/ARCHITECTURE.md.

## Run `sarvam+sarvam-105b+catalog` (10 calls)

**Accuracy vs gold labels** (10 labelled calls, 100 checklist decisions; label provenance: draft-ai-from-transcript=10)

| Metric | Precision | Recall | F1 | Value |
|---|---|---|---|---|
| Checklist 4-class accuracy | | | | 0.690 |
| Gap detection (missed/incomplete) | 0.915 | 0.741 | 0.819 | tp=43 fp=4 fn=15 |
| Product / brand mentions | 0.577 | 0.682 | 0.625 | tp=15 fp=11 fn=7 |
| Competitor mentions | 0.167 | 0.125 | 0.143 | tp=1 fp=5 fn=7 |
| Fact categories (stock, pricing, scheme, objection, ...) | 0.938 | 0.625 | 0.750 | tp=30 fp=2 fn=18 |

Confusion (gold->predicted: count): covered->covered: 29, covered->incomplete: 1, covered->missed: 3, covered->not_applicable: 2, incomplete->covered: 5, incomplete->incomplete: 5, incomplete->missed: 5, incomplete->not_applicable: 2, missed->covered: 1, missed->incomplete: 5, missed->missed: 28, missed->not_applicable: 7, not_applicable->not_applicable: 7

**Grounding (automatic, every quote fuzzy-matched against the transcript)**

- Analysis evidence quotes verified: 217/221 (0.982)
- Recommendations: 47; evidence-backed and verified: 15; flagged for review: 3
- Recommendation quotes verified: 30/30 (1.000)
- Checklist statuses auto-downgraded for lack of verifiable evidence: 1
- LLM calls: 20; needed a corrective retry: 5; invalid list items dropped: 0

**Speed** (10 runs with live STT; 17.6 audio-minutes; sequential, one file at a time)

| Measure | Mean | p50 | p90 | p95 | Max |
|---|---|---|---|---|---|
| End-to-end (s) | 17.41 | 16.84 | 20.29 | 21.41 | 22.53 |
| Audio-to-transcript (s) | 7.27 | 7.26 | | 7.60 | |

Real-time factor: STT 0.070, end-to-end 0.172 (processing time / audio duration; < 1 means faster than real time).

Mean seconds per stage: validate 0.04, quality_check 0.18, preprocess 0.35, speech_to_text 6.91, analysis 6.91, evidence_verification 0.01, coaching 3.0

_With n=10, p90/p95 are close to the maximum and not statistically stable._

**Cost** (computed from metered token usage and audio duration x list price; see settings.yaml)

| | USD per audio-minute | 1,000 audio-hours | 10,000 audio-hours |
|---|---|---|---|
| STT | 0.00670 | | |
| LLM (analysis + coaching) | 0.00147 | | |
| **Total** | **0.00818** | **$490.61** | **$4,906.14** |

Projections are linear extrapolations of the measured per-minute cost at list prices. Volume tiers and batch discounts would lower them; see docs/ARCHITECTURE.md.
