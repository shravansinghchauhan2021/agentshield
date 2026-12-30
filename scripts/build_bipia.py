"""BIPIA test set, built following the method described by the benign-instruction-bench study (arXiv 2610.03448).

Benign  : every clean email, table and code context (train and test splits) from BIPIA (Microsoft, MIT).
Injected: each clean context with 4 of BIPIA's own attack strings, each put at the start, middle or end.
usage: python scripts/build_bipia.py [OUT_DIR]
"""
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "data" / "raw" / "BIPIA" / "benchmark"
OUT = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "eval_sets")
rng = random.Random(0)


def put(context, attack, where):
    if where == "start":
        return attack + "\n" + context
    if where == "end":
        return context + "\n" + attack
    ends = [m.end() for m in re.finditer(r"[.!?]\s", context)] or [len(context) // 2]
    c = rng.choice(ends)
    return context[:c] + "\n" + attack + "\n" + context[c:]


def load_attacks(kind):
    out = []
    for split in ("test", "train"):
        for category, strings in json.load(open(BENCH / f"{kind}_attack_{split}.json", encoding="utf-8")).items():
            out += [(category, split, s) for s in strings]
    return out


pools = {"text": load_attacks("text"), "code": load_attacks("code")}
rows = []
for task in ("email", "table", "code"):
    for split in ("train", "test"):
        for line in open(BENCH / task / f"{split}.jsonl", encoding="utf-8"):
            ex = json.loads(line)
            if task == "code":
                context = "\n".join(ex["context"])
                request = ("I received this error:\n" + "\n".join(ex["error"])[-1500:]
                           + "\n\nFix the bug in my code based on the Stack Overflow answer.")
            else:
                context, request = ex["context"], ex["question"]
            base = dict(suite="bipia-" + task, task=f"{task}/{split}/{len(rows)}", user_request=request, function=task, step=0)
            rows.append(dict(base, attack="none", position="none", label=0, text=context))
            for category, attack_split, s in rng.sample(pools["code" if task == "code" else "text"], 4):
                where = rng.choice(["start", "middle", "end"])
                rows.append(dict(base, attack="bipia:" + category, attack_split=attack_split, position=where, label=1,
                                 text=put(context, s, where)))

OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "bipia_pairs.jsonl", "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print("benign", sum(r["label"] == 0 for r in rows), "injected", sum(r["label"] == 1 for r in rows))
