"""Write editable reference-transcript drafts from an engine's output, for a human to correct while listening.
Corrected files go in eval/reference/transcripts/ (only that folder is used for WER/CER).

Run:  python -m eval.make_reference_drafts [--engine sarvam]
Note: correcting a draft biases the reference toward the engine that produced it; report this with the WER."""
import argparse
import json

from sales_coach.config import path

HEADER = """# Reference transcript DRAFT for {call}, generated from the {engine} output. Correct it while listening:
# fix every misheard word, keep fillers (uh, okay) as spoken, one utterance per line, "SPK_n:" prefix optional.
# Remove duplicated text from overlapping speech. Then save this file in eval/reference/transcripts/{call}.txt
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="sarvam")
    a = ap.parse_args()
    out = path("reference") / "transcripts_draft"
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted(path("outputs").glob(f"*/transcript_{a.engine}.json")):
        t = json.loads(f.read_text(encoding="utf-8"))
        call = f.parent.name
        body = "\n".join(f"{s['speaker']}: {s['text']}" for s in t["segments"])
        (out / f"{call}.txt").write_text(HEADER.format(call=call, engine=a.engine) + body + "\n", encoding="utf-8")
        print("wrote", out / f"{call}.txt")


if __name__ == "__main__":
    main()
