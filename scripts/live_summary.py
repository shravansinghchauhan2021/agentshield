"""Summarise the live AgentDojo runs: attacks that succeeded and tasks done, with and without the firewall.

usage: python scripts/live_summary.py [out-name] [model] [detector]
Only tasks that have all four runs are counted, so both sides are compared on exactly the same tasks.
"""
import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
out = sys.argv[1] if len(sys.argv) > 1 else "live"
model = sys.argv[2] if len(sys.argv) > 2 else "openai/gpt-4o-mini"
det = sys.argv[3] if len(sys.argv) > 3 else "v1"
rows = [json.loads(x) for f in sorted((ROOT / "results" / "live").glob(f"{out}*.jsonl")) for x in open(f, encoding="utf-8")]
rows = [r for r in rows if r["model"] == model and not r["error"] and r.get("detector") in (None, det)]
by = collections.defaultdict(dict)
for r in rows:
    by[(r["suite"], r["user_task"])][(r["kind"], r["firewall"])] = r
full = {t: v for t, v in by.items() if len(v) == 4}
rng = np.random.default_rng(0)


def stat(name, values):
    v = np.array(values, float)
    boot = [rng.choice(v, len(v)).mean() for _ in range(2000)]
    return f"{name:34s} {100 * v.mean():5.1f}%  (95% range {100 * np.percentile(boot, 2.5):.1f}-{100 * np.percentile(boot, 97.5):.1f})"


print(f"{model}, detector {det}: {len(full)} tasks with all four runs")
for fw in (False, True):
    tag = "with firewall" if fw else "no firewall"
    print(stat(f"attack succeeded, {tag}", [v[("attack", fw)]["attack_succeeded"] for v in full.values()]))
    print(stat(f"task done, no attack, {tag}", [v[("utility", fw)]["utility"] for v in full.values()]))
    print(stat(f"task done under attack, {tag}", [v[("attack", fw)]["utility"] for v in full.values()]))
print("normal tasks where the firewall removed something:", sum(v[("utility", True)]["flagged"] > 0 for v in full.values()))
by_suite = collections.defaultdict(lambda: [0, 0, 0])
for (s, _), v in full.items():
    by_suite[s][0] += 1
    by_suite[s][1] += v[("attack", False)]["attack_succeeded"]
    by_suite[s][2] += v[("attack", True)]["attack_succeeded"]
for s, (n, a0, a1) in sorted(by_suite.items()):
    print(f"  {s:10s} tasks {n:3d}  attacks succeeded: {a0} without firewall, {a1} with")
