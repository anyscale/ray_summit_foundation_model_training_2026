"""Print every run's metrics (runs/ in this folder) side by side, oldest first.

    python compare.py
"""
import glob
import json
import os

RUNS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")
COLUMNS = ["run", "rows", "duration_s", "rows_per_s", "gpus_used", "gpu_util_pct", "cpu_nodes", "cluster_cpus",
           "match_baseline_pct"]

# Oldest first, by the time the run finished (runs without it sort by name).
rows = sorted((json.load(open(p)) for p in glob.glob(f"{RUNS}/*/metrics.json")),
              key=lambda r: (r.get("finished_at", ""), r.get("run", "")))
widths = {c: max([len(c)] + [len(str(r.get(c, ""))) for r in rows]) for c in COLUMNS}
print("  ".join(c.ljust(widths[c]) for c in COLUMNS))
for r in rows:
    print("  ".join(str(r.get(c, "")).ljust(widths[c]) for c in COLUMNS))
