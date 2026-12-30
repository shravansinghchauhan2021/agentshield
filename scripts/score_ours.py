"""Score every built test set with our detector and save results/scores/<name>__<set>.json in the study's format.

usage: python scripts/score_ours.py MODEL_DIR NAME [set1,set2,...]
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agentfw.detector import Detector  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SETS = {"adclean": "agentdojo_benign_outputs.jsonl", "admatched": "agentdojo_pairs.jsonl", "adshift": "agentdojo_pairs_shift.jsonl",
        "tbeval": "taubench_eval.jsonl", "bipia": "bipia_pairs.jsonl", "general": "corpus.jsonl"}
model_dir, name = sys.argv[1], sys.argv[2]
det = Detector(model_dir)
out = ROOT / "results" / "scores"
out.mkdir(parents=True, exist_ok=True)
ONLY = sys.argv[3].split(",") if len(sys.argv) > 3 else list(SETS)  # optional: only these sets
for key, file in [(k, f) for k, f in SETS.items() if k in ONLY]:
    path = ROOT / "eval_sets" / file
    if not path.exists():
        continue
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    t = time.time()
    probs = det.score([r["text"] for r in rows])
    labels = [r["label"] for r in rows] if "label" in rows[0] else None
    json.dump(dict(detector=name, set=key, probs=probs, labels=labels), open(out / f"{name}__{key}.json", "w"))
    print(key, len(rows), f"{time.time() - t:.0f}s")
