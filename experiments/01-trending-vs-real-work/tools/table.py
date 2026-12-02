#!/usr/bin/env python3
"""Print every leg's per-task scores, totals, machine hours and passing tasks per hour.

Usage: python3 tools/table.py [LEGS_DIR]      (default: results/legs next to this folder)
Reads the leg files the harness writes (one JSON file per model). Standard library only.
"""
import json
import sys
from pathlib import Path

legs_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "results" / "legs"
legs = {p.stem: json.loads(p.read_text()) for p in sorted(legs_dir.glob("*.json"))}
if not legs:
    sys.exit(f"no leg files in {legs_dir}")
labels = sorted(legs, key=lambda k: -sum(t["score"] for t in legs[k]["tasks"]))
ids = [t["id"] for t in legs[labels[0]]["tasks"]]
score = {k: {t["id"]: t["score"] for t in legs[k]["tasks"]} for k in labels}

print("| task | " + " | ".join(labels) + " |")
print("|---|" + "---|" * len(labels))
for i in ids:
    kind = next(t["kind"] for t in legs[labels[0]]["tasks"] if t["id"] == i)
    print(f"| {i} ({kind}) | " + " | ".join(str(score[k].get(i, "-")) for k in labels) + " |")
print()
print("| leg | total | coding | extraction | machine hours | passing tasks per hour | output tokens |")
print("|---|---|---|---|---|---|---|")
for k in labels:
    t = legs[k]["tasks"]
    total = sum(x["score"] for x in t)
    build = sum(x["score"] for x in t if x["kind"] == "build")
    hours = legs[k]["active_seconds"] / 3600
    tokens = sum(x.get("output_tokens", 0) for x in t)
    print(f"| {k} | {total} | {build} | {total - build} | {hours:.2f} | {total / hours:.1f} | {tokens} |")
