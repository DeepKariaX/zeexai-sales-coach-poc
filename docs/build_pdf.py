"""Build docs/ARCHITECTURE.pdf from ARCHITECTURE.md + measured results (outputs/eval/results.md).
Uses a headless Chromium browser (Edge or Chrome) to print HTML to PDF.
Run:  python docs/build_pdf.py  [--browser PATH]"""
import argparse
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import markdown

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent
BROWSERS = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            shutil.which("chromium") or "", shutil.which("google-chrome") or "", shutil.which("msedge") or ""]
CSS = """
@page { size: A4; margin: 16mm 14mm; }
body { font-family: 'Segoe UI', Helvetica, Arial, sans-serif; font-size: 10.5pt; line-height: 1.45; color: #1a1a1a; }
h1 { color: #14213d; border-bottom: 3px solid #1f3a68; padding-bottom: 6px; }
h2 { color: #1f3a68; margin-top: 22px; border-bottom: 1px solid #d0d7e2; padding-bottom: 3px; page-break-after: avoid; }
h3, h4 { color: #1f3a68; page-break-after: avoid; }
table { border-collapse: collapse; width: 100%; margin: 8px 0 12px; font-size: 9.3pt; page-break-inside: avoid; }
th { background: #1f3a68; color: white; text-align: left; padding: 5px 6px; }
td { border: 1px solid #d0d7e2; padding: 4px 6px; vertical-align: top; }
tr:nth-child(even) td { background: #f6f8fb; }
code { background: #f0f2f5; padding: 1px 4px; border-radius: 3px; font-size: 9pt; }
img { max-width: 100%; }
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--browser")
    a = ap.parse_args()
    md = (DOCS / "ARCHITECTURE.md").read_text(encoding="utf-8")
    res = ROOT / "outputs" / "eval" / "results.md"
    if res.exists():  # demote result headings under section 10, drop its own title
        body = re.sub(r"^# .*\n", "", res.read_text(encoding="utf-8"), count=1, flags=re.M)
        md = md.replace("<!-- RESULTS -->", re.sub(r"^(#+) ", r"\1## ", body, flags=re.M))
    else:
        print("warning: outputs/eval/results.md missing; run `python -m eval.evaluate` first", file=sys.stderr)
    if "<!--" in md:
        print("warning: unfilled placeholder comments remain in ARCHITECTURE.md", file=sys.stderr)
    html = markdown.markdown(md, extensions=["tables", "fenced_code"])
    html = html.replace('<img alt="Data flow" src="dataflow.svg" />', (DOCS / "dataflow.svg").read_text(encoding="utf-8"))
    out_html = DOCS / "ARCHITECTURE.html"
    out_html.write_text(f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>AI Sales Coach: Architecture</title>"
                        f"<style>{CSS}</style></head><body>{html}</body></html>", encoding="utf-8")
    browser = a.browser or next((b for b in BROWSERS if b and Path(b).exists()), None)
    if not browser:
        sys.exit(f"no Chromium browser found; open {out_html} and print to PDF manually")
    pdf = DOCS / "ARCHITECTURE.pdf"
    t0 = time.time() - 1
    subprocess.run([browser, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf}", out_html.as_uri()], check=True, capture_output=True)
    last = -1  # Edge may hand the job to a running instance and return before the PDF is written
    for _ in range(60):
        size = pdf.stat().st_size if pdf.exists() and pdf.stat().st_mtime >= t0 else -1
        if size > 0 and size == last:
            print(f"written: {pdf}")
            return
        last = size
        time.sleep(1)
    sys.exit(f"the browser did not write {pdf} within 60 s; open {out_html} and print to PDF manually")


if __name__ == "__main__":
    main()
