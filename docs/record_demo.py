"""Record the demo video: starts the Streamlit app, drives it in Edge with Playwright, captions every step,
and writes demo/sales_coach_demo.mp4 (git-ignored; share it separately).
The live run writes to demo/outputs, so the committed benchmark outputs stay untouched.

Run:  python docs/record_demo.py [--call Mock_Call_08] [--llm sarvam] [--port 8599]
      --llm picks the provider for the live run; when it is not Gemini, the saved Gemini benchmark result for the
      same call is shown afterwards.
Needs: pip install playwright (uses the installed Microsoft Edge; no browser download)."""
import argparse
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sales_coach.config import S  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "demo"
CAPTION_JS = """t => {
  let d = document.getElementById('demo-caption');
  if (!d) {
    d = document.createElement('div'); d.id = 'demo-caption';
    d.style.cssText = 'position:fixed;left:50%;bottom:22px;transform:translateX(-50%);max-width:82%;z-index:2147483647;'
      + 'background:rgba(20,33,61,.93);color:#fff;font:600 19px "Segoe UI",sans-serif;padding:11px 22px;'
      + 'border-radius:10px;box-shadow:0 4px 18px rgba(0,0,0,.35);text-align:center;line-height:1.35;pointer-events:none';
    document.body.appendChild(d);
  }
  d.textContent = t; d.style.display = t ? 'block' : 'none';
}"""
SCROLL_JS = """n => { const el = document.querySelector('[data-testid="stMain"]') || document.scrollingElement;
  n === 0 ? el.scrollTo({top: 0}) : el.scrollBy({top: n, behavior: 'smooth'}); }"""


def wait_for_server(url: str, proc, timeout=90):
    end = time.time() + timeout
    while time.time() < end:
        if proc.poll() is not None:
            sys.exit("streamlit exited early")
        try:
            if urllib.request.urlopen(url, timeout=2).read().strip() == b"ok":
                return
        except OSError:
            time.sleep(1)
    sys.exit("streamlit did not start")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--call", default="Mock_Call_08")
    ap.add_argument("--llm", default=S["llm"]["provider"])
    ap.add_argument("--port", type=int, default=8599)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    model = lambda prov: S["llm"][prov]["model"]
    saved = sorted((ROOT / "outputs" / a.call).glob("result_sarvam_gemini*.json"), key=lambda f: f.stat().st_mtime)
    if saved:  # offered by the app's "Show last saved result" button
        (OUT / "outputs" / a.call).mkdir(parents=True, exist_ok=True)
        shutil.copy2(saved[-1], OUT / "outputs" / a.call / saved[-1].name)
    if (ROOT / "outputs" / "eval").exists():  # the Benchmarks page reads results from the outputs folder
        shutil.copytree(ROOT / "outputs" / "eval", OUT / "outputs" / "eval", dirs_exist_ok=True)
    env = {**os.environ, "SETTINGS_OVERRIDES": "paths.outputs=demo/outputs", "PYTHONIOENCODING": "utf-8"}
    app = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app.py", "--server.headless", "true",
                            "--server.port", str(a.port), "--browser.gatherUsageStats", "false"],
                           cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_for_server(f"http://localhost:{a.port}/_stcore/health", app)
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="msedge")
            ctx = browser.new_context(viewport={"width": 1440, "height": 900}, record_video_dir=str(OUT),
                                      record_video_size={"width": 1440, "height": 900})
            page = ctx.new_page()

            def say(text, hold=4.5):
                page.evaluate(CAPTION_JS, text)
                page.wait_for_timeout(int(hold * 1000))

            def scroll(px, hold=2.5):
                page.evaluate(SCROLL_JS, px)
                page.wait_for_timeout(int(hold * 1000))

            def pick(label, option):
                page.locator('[data-testid="stSelectbox"]').filter(has_text=label).get_by_role("button", name="Open").click()
                page.get_by_role("option", name=option, exact=True).click()
                page.wait_for_timeout(800)

            def tab(name, caption, hold=5):
                page.get_by_role("tab", name=re.compile(name)).click()
                page.wait_for_timeout(600)
                say(caption, hold)

            page.goto(f"http://localhost:{a.port}")
            page.get_by_role("button", name=re.compile("Run pipeline")).wait_for(timeout=90000)  # widgets loaded
            say("AI Sales Coach POC: a recorded field visit becomes a verified checklist, gap analysis and coaching", 5)
            say("Design rule: the LLM proposes, the code verifies. Every claim must quote the transcript", 5)
            pick("Recording", f"{a.call}.m4a")
            say(f"Audio input: {a.call}.m4a, a real field recording (rep and pharmacist, Indian English)", 5)
            if a.llm != S["llm"]["provider"]:
                pick("Analysis LLM", a.llm)
            say(f"Speech-to-text: Sarvam saaras:v4 with diarization. Analysis and coaching: {model(a.llm)}", 5)

            page.get_by_role("button", name=re.compile("Run pipeline")).click()
            say("Live run: validate, quality check, clean audio, transcribe, analyse, verify, coach", 1)
            done = page.get_by_text(re.compile(r"^(Done in|Failed)")).first
            done.wait_for(timeout=300000)
            if done.inner_text().startswith("Failed"):  # e.g. provider overloaded: show the fallback honestly
                say("Gemini is unavailable right now, so this run switches to Sarvam 105B", 4)
                pick("Analysis LLM", "sarvam")
                page.get_by_role("button", name=re.compile("Run pipeline")).click()
                page.get_by_text(re.compile(r"^Done in")).first.wait_for(timeout=300000)
            page.wait_for_timeout(1000)
            page.get_by_text(re.compile(r"^Done in")).first.click()  # expand the per-stage timings
            say("Actual processing time for this file: every stage is timed live, plus the real-time factor", 6)
            scroll(450)
            say("Visit score and totals are computed in code from verified statuses, not by the LLM", 5)

            tab("Coaching", "Coaching: one recommendation per gap, with a tailored next-visit question", 4)
            scroll(400, 3)
            say("Each recommendation cites verified transcript lines. Unverifiable ones are flagged for review", 5)
            tab("Checklist", "Checklist: 10 configurable activities, each covered, incomplete, missed or not applicable", 4)
            missed = page.get_by_text(re.compile("missed ·")).first
            if missed.count():
                missed.click()
                say("A missed activity, with the model's rationale and the evidence it cited", 5)
            tab("Conversation intelligence", "Conversation intelligence: speaker roles, questions asked and answers", 4)
            scroll(400, 2)
            say("Extracted facts: products, competitors, stock, pricing, schemes, objections, commitments", 5)
            scroll(0, 0.5)
            tab("Transcript", "Transcript with segment ids, timestamps and speakers. Overlapping speech is flagged", 6)
            tab("Timing", "Per-stage seconds, token usage and cost for this visit", 5)
            tab("JSON", "Structured output: the full visit report as JSON, ready for a CRM or dashboard", 5)
            if a.llm != "gemini" and saved:
                scroll(0, 0.5)
                pick("Analysis LLM", "gemini")
                page.get_by_role("button", name=re.compile("Show last saved result")).click()
                page.wait_for_timeout(1500)
                say(f"Default configuration ({model('gemini')}): the saved result for the same call from the "
                    "10-call benchmark run", 6)
                scroll(450, 2)
                say("Same pipeline and verifier; Gemini scored higher on checklist accuracy, so it is the default", 5)
                tab("Checklist", "Its checklist for this visit, each status backed by verified quotes", 5)

            scroll(0, 0.5)
            page.get_by_test_id("stSidebar").get_by_text("Live call").click()
            page.get_by_role("button", name=re.compile("Start call")).wait_for()
            pick("Recording", f"{a.call}.m4a")
            say("Live call mode: the same checks run DURING the call, like the 'AI Analysis (Live)' panel", 5)
            say("The call audio streams live to Sarvam's realtime WebSocket (saaras:v4), as the rep's phone would send it", 4)
            page.get_by_role("button", name=re.compile("Start call")).click()
            say("Each utterance is transcribed as the speaker pauses, then the checklist is re-assessed and verified", 20)
            say("Covered x/10, open high-priority gaps, and an 'ask now' prompt for the next topic", 20)
            say("Covered items stay covered once verified; the update lag is shown in the progress bar", 18)
            page.get_by_text(re.compile("Feedback ready")).first.wait_for(timeout=300000)
            say("Call ended: coaching is ready seconds after hang-up, not after a batch run", 6)
            scroll(500, 2)
            say("Post-call coaching: missed high-priority topics and tailored next-visit questions", 6)
            scroll(0, 0.5)
            page.get_by_test_id("stSidebar").get_by_text("Supervisor (stage 6)").click()
            page.get_by_text("Supervisor view").wait_for()
            say("Stage 6: follow-up tracking. SIMULATED reps and dates; each visit's analysis is real output", 5)
            say("Earlier recommendations are checked in the rep's next visit; repeated gaps raise alerts", 5)
            scroll(500, 3)
            say("Score trend and checklist history across visits", 4)
            scroll(600, 3)
            say("Every recommendation with its follow-up outcome: implemented, partial or not implemented", 5)

            scroll(0, 0.5)
            page.get_by_test_id("stSidebar").get_by_text("Benchmarks").click()
            page.get_by_text("Summary across runs").wait_for()
            say("Benchmarks on all 10 calls: accuracy, speed and cost, measured, not estimated", 5)
            say("Gemini 3.6 Flash: checklist accuracy 0.88 vs 0.72 for Sarvam 105B, so it is the default", 6)
            scroll(700, 3)
            say("Grounding: every quote is fuzzy-matched against the transcript. Speed: latency percentiles and RTF", 5)
            say("Code, architecture PDF and measured results are in the repository. Thank you!", 5)
            video = page.video.path()
            ctx.close()
            browser.close()
    finally:
        app.terminate()

    mp4 = OUT / "sales_coach_demo.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "20", "-movflags", "+faststart", str(mp4)], check=True)
    Path(video).unlink()
    print(f"written: {mp4}")


if __name__ == "__main__":
    main()
