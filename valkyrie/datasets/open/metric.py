# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Mean reward and accuracy over tasks. Harbor runs: uv run metric.py -i rewards.jsonl -o metric.json"""
import argparse
import json

ap = argparse.ArgumentParser()
ap.add_argument("-i", "--input", required=True)
ap.add_argument("-o", "--output", required=True)
a = ap.parse_args()
sums, n = {}, 0
with open(a.input) as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        n += 1
        if not r:
            r = {"reward": 0.0}
        for k, v in r.items():
            if isinstance(v, (int, float)):
                sums[k] = sums.get(k, 0.0) + float(v)
out = {k: v / n for k, v in sums.items()} if n else {"reward": 0.0}
out.setdefault("reward", 0.0)
out["n_tasks"] = float(n)
with open(a.output, "w") as f:
    json.dump(out, f)
