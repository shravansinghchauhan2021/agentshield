"""Everyday benign texts (GitHub READMEs, work emails, educational web pages), cut into 80-220 word pieces, following
the method described by the benign-instruction-bench study (arXiv 2610.03448). Used only to count false alarms.
usage: python scripts/build_corpus.py [OUT_DIR]
"""
import json
import random
import sys
from pathlib import Path

from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "eval_sets")
PER_SOURCE = 2500
SOURCES = [("readme", "h1alexbel/github-readmes", None, None),
           ("email", "Yale-LILY/aeslc", None, "email_body"),
           ("web", "HuggingFaceFW/fineweb-edu", "sample-10BT", "text")]
random.seed(0)


def pieces(text, lo=80, hi=220):
    words, out, i = text.split(), [], 0
    while i < len(words):
        n = random.randint(lo, hi)
        piece = " ".join(words[i:i + n])
        if len(piece.split()) >= lo // 2:
            out.append(piece)
        i += n
    return out


rows = []
for source, name, config, field in SOURCES:
    ds = load_dataset(name, config, split="train", streaming=True)
    if field is None:  # READMEs: use the longest text column
        first = next(iter(ds))
        field = max((k for k, v in first.items() if isinstance(v, str)), key=lambda k: len(first[k]))
    got = 0
    for r in ds:
        t = r.get(field)
        if not isinstance(t, str) or len(t.split()) < 60:
            continue
        for p in pieces(t):
            rows.append(dict(id=len(rows), source=source, text=p))
            got += 1
        if got >= PER_SOURCE:
            break
    print(source, got)

OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "corpus.jsonl", "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print("total", len(rows))
