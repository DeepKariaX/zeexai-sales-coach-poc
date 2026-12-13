# Demo video script (about 8–9 minutes, screen recording)

The brief requires the video to show: audio input, transcript generation, conversation extraction, checklist results,
missed activities, coaching recommendations, structured output and **actual processing time**.

Before recording: `.env` filled in. The 10-call results, the stage-6 simulation and the benchmarks are already in `outputs/`.
Do not re-run all 10 calls on a free-tier Gemini key: it allows 20 requests per model per day, which is 10 visits, and the live
demo needs 2 requests. If Gemini returns 429 or 503 mid-recording, pick `sarvam` in the LLM selector and carry on.
Windows: Win+Alt+R (Xbox Game Bar) or OBS. Automated alternative: `python docs/record_demo.py --llm sarvam` records a
captioned walk-through of every step below to `demo/sales_coach_demo.mp4`.

| Time | Show | Say (one line) |
|---|---|---|
| 0:00 | README / architecture diagram (docs/ARCHITECTURE.pdf, section 2) | "Hybrid design: Sarvam Indic ASR with diarization, a schema-constrained LLM, and a code verifier that checks every quoted claim against the transcript." |
| 0:45 | `streamlit run app.py` → Analyse visit → pick a sample call → play 5 s of audio | "Audio input: a real m4a field recording." |
| 1:00 | Leave "reuse cached transcript" **off** → Run pipeline. Keep the stage list with live timings on screen | "Each stage is timed live: validation, preprocessing, speech-to-text, analysis, evidence verification, coaching." |
| 2:00 | Status bar: total seconds, audio length, RTF; the metric tiles | "Actual processing time and real-time factor for this file." |
| 2:15 | **Transcript** tab: speakers, timestamps, flags | "Diarized, timestamped transcript in the original language; low-confidence segments are flagged, not guessed." |
| 2:45 | **Conversation intelligence** tab: questions/answers, products, competitors, stock, pricing, objections, commitments | "Every row has a verified quote." |
| 3:30 | **Checklist** tab: open one covered, one missed, one with a review flag | "Covered / incomplete / missed / not-applicable, each with evidence. Anything the model claimed without a traceable quote is downgraded and flagged." |
| 4:15 | **Coaching** tab: high-priority recommendation with suggested question in Hinglish + English and its evidence | "Recommendations come only from verified gaps and are tied to what the retailer actually said." |
| 5:00 | **JSON** tab → download | "The full structured output." |
| 5:20 | **Timing & cost** tab | "Per-stage seconds, tokens and cost for this visit." |
| 5:30 | **Live call** page → pick a recording → Start call; wait for "Feedback ready" | "The same checks during the call: audio streams to Sarvam's realtime WebSocket, each utterance is transcribed as the speaker pauses, and the rep sees questions covered, open high-priority gaps and what to ask now. Feedback is ready 8–15 s after hang-up." |
| 7:00 | Supervisor page → rep with alerts: score trend, item history, recommendation follow-up | "Stage 6, simulated reps and dates: earlier recommendations are checked against the next visit, and repeated high-priority gaps raise an alert." |
| 7:50 | Benchmarks page → summary table at the top | "Every run measured on the same 10 calls. Gemini 3.6 Flash beat Sarvam 105B on checklist accuracy, 0.88 against 0.72, so it is the default, even though it is slower and costs more. Below: extraction F1, grounding, latency percentiles, RTF, and cost per minute projected to 1,000 and 10,000 hours." |
| 8:35 | Terminal: `python -m sales_coach.cli analyze <file> --language hi-IN` | "Same pipeline from the CLI for batch processing." |
