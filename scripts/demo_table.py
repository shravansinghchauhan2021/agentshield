"""Write web/static/offline.json, the comparison table on the demo page, from results/comparison.json.

usage: python scripts/compare.py ours  then  python scripts/demo_table.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
table = json.load(open(ROOT / "results" / "comparison.json"))
rows = [dict(name="AgentShield (ours)" if n == "** ours" else n, ours=n == "** ours", AD=r.get("AD_tpr1"), ADS=r.get("ADS_tpr1"),
             TB=r.get("TB_tpr1"), BI=r.get("BI_tpr1")) for n, r in table.items() if not n.startswith("** ") or n == "** ours"]
rows.sort(key=lambda r: -(r["AD"] or 0))
json.dump(rows, open(ROOT / "web" / "static" / "offline.json", "w"), indent=1)
print(len(rows), "rows")
