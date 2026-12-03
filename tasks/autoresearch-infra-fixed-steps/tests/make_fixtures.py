#!/usr/bin/env python3
"""Rebuild tests/fixtures/ from the public gist of PenguinHarness#1551 (paired-probe.jsonl and
paired-train-summaries.txt: six timing groups and three data runs of the baseline, c4 and c6 on one A100).

usage: make_fixtures.py <gist-checkout> [run ...]    (default runs: g1-base g1-c4 g1-c6 data-base data-c4 data-c6)

The probe lines and the train.py summary are the real ones. meta.json is synthetic: the gist does not keep the
launch and exit times, so the exit is placed 20 s after the last update and the launch so that the process
lasted `total_seconds` (the summary's own figure).
"""
import json
import re
import sys
from pathlib import Path

gist = Path(sys.argv[1])
runs = sys.argv[2:] or ["g1-base", "g1-c4", "g1-c6", "data-base", "data-c4", "data-c6"]
dest = Path(__file__).resolve().parent / "fixtures"
probe = {}
for line in (gist / "paired-probe.jsonl").read_text().splitlines():
    x = json.loads(line)
    probe.setdefault(x["run"], []).append(x["line"])
summ = {}
for m in re.finditer(r"===== (\S+) \(exit (\d+).*?\)\n(.*?)(?=\n=====|\Z)", (gist / "paired-train-summaries.txt").read_text(), re.S):
    summ[m.group(1)] = (int(m.group(2)), m.group(3).strip())
for r in runs:
    d = dest / r
    d.mkdir(parents=True, exist_ok=True)
    (d / "probe.jsonl").write_text("\n".join(json.dumps(x) for x in probe[r]) + "\n")
    rc, body = summ[r]
    (d / "train.log").write_text("---\n" + body + "\n")
    total = float(re.search(r"total_seconds:\s+([\d.]+)", body).group(1))
    t_last = max(x["t"] for x in probe[r] if "t" in x)
    t_end = t_last + 20.0
    (d / "meta.json").write_text(json.dumps({"exit": rc, "t_launch": t_end - total, "t_end": t_end}))
print("wrote", ", ".join(runs), "to", dest)
