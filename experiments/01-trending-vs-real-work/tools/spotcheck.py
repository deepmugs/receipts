#!/usr/bin/env python3
"""How often a small spot check keeps the order of the full run.

Usage: python3 tools/spotcheck.py [LEGS_DIR] [LABEL ...]
Takes each leg's per-task scores on the whole set, then checks every possible pick of
5, 10 and 15 tasks (not a random sample, so the answer is the same every run) and prints
how often the full order of the legs, by total score, held on the pick. A tie counts as
the order not holding. With no labels it uses every leg in the folder.

Experiment 01 ran it on 4 legs (qwen3.8-flash-next-prod, qwen3.8-27b, inkling-2-mini,
qwen3.6-35b-a3b); results/spotcheck-numbers.json holds that run's output.
"""
import itertools
import json
import sys
from pathlib import Path

args = sys.argv[1:]
legs_dir = Path(args.pop(0)) if args else Path(__file__).resolve().parent.parent / "results" / "legs"
files = [legs_dir / f"{a}.json" for a in args] if args else sorted(legs_dir.glob("*.json"))
scores = {}
for f in files:
    d = json.loads(f.read_text())
    scores[f.stem] = [t["score"] for t in d["tasks"]]
order = sorted(scores, key=lambda k: -sum(scores[k]))
n_tasks = len(scores[order[0]])
print("full order:", " > ".join(f"{k} ({sum(scores[k])})" for k in order))
for n in (5, 10, 15):
    if n >= n_tasks:
        continue
    held = total = 0
    for pick in itertools.combinations(range(n_tasks), n):
        sums = [sum(scores[k][i] for i in pick) for k in order]
        total += 1
        held += all(sums[i] > sums[i + 1] for i in range(len(sums) - 1))
    print(f"{n} tasks: the order held in {held / total * 100:.1f}% of {total:,} picks")
