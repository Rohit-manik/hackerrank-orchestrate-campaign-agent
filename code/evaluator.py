import json, csv
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
rows = list(csv.DictReader(open(ROOT / "output.csv", encoding="utf-8")))
reqs = pd.read_csv(ROOT / "dataset" / "marketing_requests.csv")
budgets = dict(zip(reqs["case_id"], reqs["budget_usd"].astype(float)))
bad = 0
for r in rows:
    alloc = json.loads(r["allocations_json"] or "[]")
    tot = sum(float(a.get("allocation_usd", 0)) for a in alloc) + float(r["unallocated_budget_usd"] or 0)
    if abs(tot - float(budgets.get(r["case_id"], tot))) > 1.0:
        bad += 1
print("rows=" + str(len(rows)))
print("budget_mismatch=" + str(bad))
print("pass_rate=" + str(round(100.0 * (len(rows) - bad) / max(1, len(rows)), 1)))
