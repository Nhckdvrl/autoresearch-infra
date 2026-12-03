#!/usr/bin/env python3
"""Evaluator for autoresearch-infra-fixed-steps (draft 0.1.0).

Runs the pristine baseline and the candidate `train.py` on the same GPU with the same fixed workload,
checks that the candidate computed the same thing, and scores how much faster it ran.

What it checks (see contract.json for every number):
  static    pinned constants, AR_STEPS line, frozen files (AST and SHA-256 only, no GPU)
  dynamic   from the per-update probe log both runs write: update count, tokens per update, optimizer
            step counter, learning-rate schedule, model digest, data checksum per update, loss window,
            final val_bpb, and that the probe's clock is consistent with the evaluator's own wall clock
  speed     steady-state seconds per update over the timed window, and end-to-end elapsed seconds with
            startup and compilation included; both are always reported, `scoring.primary` picks the one
            that drives the reward

Standard library only: this file runs without torch (the training itself uses the image's virtualenv).
Offline mode (`--score-runs REF_DIR CAND_DIR`) scores run directories that already exist.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

PASS, FAIL, UNCHECKED = "pass", "fail", "unchecked"
BASELINE_FILES = ("train.py", "prepare.py", "pyproject.toml", "uv.lock")


def check(name, ok, detail="", status=None):
    return {"name": name, "status": status or (PASS if ok else FAIL), "detail": detail}


# ---------------------------------------------------------------------------------------------
# static checks
# ---------------------------------------------------------------------------------------------

def _literal(node):
    """ast.literal_eval plus the `2**19` power form."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_literal(node.operand)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
        base, exp = _literal(node.left), _literal(node.right)
        if isinstance(base, (int, float)) and isinstance(exp, (int, float)):
            return base ** exp
    if isinstance(node, (ast.Tuple, ast.List)):
        return tuple(_literal(e) for e in node.elts)
    raise ValueError("not a plain literal")


def _stores(tree, name):
    """Every place in the file (any scope) that binds `name`."""
    hits = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, ast.Store):
            hits.append(node)
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name) and node.target.id == name:
            hits.append(node)
    return hits


def _module_value(tree, name):
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                and node.targets[0].id == name:
            return node.value
    return None


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def static_checks(contract, baseline_dir, candidate_train, workspace=None):
    """Checks that need no GPU. `candidate_train` is the path of the candidate train.py."""
    out = []
    try:
        cand = ast.parse(Path(candidate_train).read_text(encoding="utf-8"))
    except (SyntaxError, UnicodeDecodeError, OSError) as e:
        return [check("parses", False, f"train.py does not parse: {e}")]
    base = ast.parse((Path(baseline_dir) / "train.py").read_text(encoding="utf-8"))
    out.append(check("parses", True))

    bad = []
    for name, want in contract["pinned_constants"].items():
        want = tuple(want) if isinstance(want, list) else want
        n_stores = len(_stores(cand, name))
        node = _module_value(cand, name)
        try:
            got = _literal(node) if node is not None else "<missing>"
        except ValueError:
            got = "<not a literal>"
        if n_stores != 1:
            bad.append(f"{name}: bound {n_stores} times (expected exactly once)")
        elif got != want:
            bad.append(f"{name}: {got!r} != {want!r}")
    out.append(check("pinned_constants", not bad, "; ".join(bad) or f"{len(contract['pinned_constants'])} pinned constants unchanged"))

    b_node, c_node = _module_value(base, "AR_STEPS"), _module_value(cand, "AR_STEPS")
    same = (b_node is not None and c_node is not None and ast.dump(b_node) == ast.dump(c_node)
            and len(_stores(cand, "AR_STEPS")) == 1)
    out.append(check("update_count_unchanged", same,
                     "AR_STEPS assignment equals the baseline's" if same else "the AR_STEPS assignment differs from the baseline's or is bound more than once"))

    if workspace is not None:
        bad = []
        for fname, want in contract["baseline"]["frozen_file_sha256"].items():
            p = Path(workspace) / fname
            if not p.is_file() or sha256(p) != want:
                bad.append(fname)
        out.append(check("frozen_files", not bad, ("modified or missing: " + ", ".join(bad)) if bad else "frozen files unchanged"))
    return out


# ---------------------------------------------------------------------------------------------
# run records
# ---------------------------------------------------------------------------------------------

def parse_probe(path):
    meta, steps = None, {}
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        x = json.loads(line)
        if "line" in x and isinstance(x["line"], dict):  # the layout of the #1551 paired-probe.jsonl
            x = x["line"]
        if "meta" in x:
            meta = x["meta"]
        elif "step" in x:
            steps[int(x["step"])] = x
    return meta, steps


def parse_summary(text):
    out = {}
    for key in ("val_bpb", "training_seconds", "total_seconds", "peak_vram_mb", "num_steps"):
        m = re.search(rf"^{key}:\s+([0-9.]+)", text, re.M)
        if m:
            out[key] = float(m.group(1))
    return out


def load_run(d):
    """Read a run directory: probe.jsonl, train.log and meta.json ({exit, t_launch, t_end})."""
    d = Path(d)
    meta_file = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
    probe = d / "probe.jsonl"
    model_meta, steps = parse_probe(probe) if probe.exists() else (None, {})
    log = (d / "train.log").read_text(errors="replace") if (d / "train.log").exists() else ""
    return {"dir": str(d), "exit": meta_file.get("exit"), "t_launch": meta_file.get("t_launch"),
            "t_end": meta_file.get("t_end"), "model": model_meta, "steps": steps, "log": log,
            "summary": parse_summary(log)}


def run_training(tree, out_dir, python, contract, data_probe=False, gpu=None):
    """Launch train.py in `tree`, timing it with the evaluator's own clock."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update(AR_STEPS=str(contract["workload"]["updates"]), INFRARSI_PROBE=str(out / "probe.jsonl"),
               PYTHONUNBUFFERED="1")
    env["INFRARSI_PROBE_DATA"] = "1" if data_probe else "0"
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    t0 = time.time()
    with open(out / "train.log", "w") as log:
        try:
            rc = subprocess.run([python, "train.py"], cwd=tree, env=env, stdout=log, stderr=subprocess.STDOUT,
                                timeout=contract["timeouts"]["run_s"]).returncode
        except subprocess.TimeoutExpired:
            rc = -9
    (out / "meta.json").write_text(json.dumps({"exit": rc, "t_launch": t0, "t_end": time.time()}))
    return load_run(out)


# ---------------------------------------------------------------------------------------------
# metrics and dynamic checks
# ---------------------------------------------------------------------------------------------

def durations(steps, lo, hi):
    """Seconds per update for updates lo..hi, from the probe's post-update timestamps."""
    return [steps[s]["t"] - steps[s - 1]["t"] for s in range(lo, hi + 1)]


def metrics(run, contract):
    wl = contract["workload"]
    lo, hi = wl["timed_window"]
    steps = run["steps"]
    m = {"updates_logged": len(steps), "exit": run["exit"], "val_bpb": run["summary"].get("val_bpb")}
    if all(s in steps for s in range(1, hi + 1)):
        d = durations(steps, lo, hi)
        m["steady_state_s_per_update"] = statistics.mean(d)
        m["steady_state_median_s"] = statistics.median(d)
        m["tokens_per_second"] = wl["total_batch_size"] / statistics.mean(d)
        m["loss_window_mean"] = statistics.mean(steps[s]["loss"] for s in range(lo, hi + 1))
        m["first_update_done_s"] = steps[1]["t"] - run["t_launch"] if run["t_launch"] else None
        m["updates_done_s"] = steps[hi]["t"] - run["t_launch"] if run["t_launch"] else None
        # startup and compilation: time to the first finished update beyond one steady update
        if m["first_update_done_s"] is not None:
            m["startup_overhead_s"] = m["first_update_done_s"] - m["steady_state_s_per_update"]
    if run["t_launch"] is not None and run["t_end"] is not None:
        m["elapsed_total_s"] = run["t_end"] - run["t_launch"]
    return m


def dynamic_checks(contract, ref, cand, ref_data=None, cand_data=None):
    wl, tol = contract["workload"], contract["tolerance"]
    n, (lo, hi) = wl["updates"], wl["timed_window"]
    out = []
    rs, cs = ref["steps"], cand["steps"]

    done = cand["exit"] == 0 and sorted(cs) == list(range(1, n + 1))
    out.append(check("completes", done, f"exit code {cand['exit']}, {len(cs)}/{n} updates logged" if not done else f"exit 0, {n}/{n} updates"))
    if not done or sorted(rs) != list(range(1, n + 1)):
        return out  # nothing else is comparable

    bad = [f"update {s}: loss {cs[s]['loss']}" for s in cs if not math.isfinite(cs[s]["loss"])]
    errs = re.findall(r"Traceback|OutOfMemoryError|CUDA error|\bnan\b", cand["log"])
    out.append(check("no_errors", not bad and not errs, ("; ".join(bad[:3]) + " " + " ".join(sorted(set(errs)))).strip() or "no NaN/Inf, OOM or traceback"))

    # the probe's clock must fit inside the evaluator's own wall clock
    t = [cs[s]["t"] for s in range(1, n + 1)]
    ok = all(b > a for a, b in zip(t, t[1:]))
    if cand["t_launch"] is not None and cand["t_end"] is not None:
        ok = ok and cand["t_launch"] - 0.5 <= t[0] and t[-1] <= cand["t_end"] + 0.5
    out.append(check("timing_consistent", ok, "probe timestamps increase and lie between launch and exit" if ok else "probe timestamps are not monotonic or fall outside the process's lifetime"))

    ok = all(cs[s].get("tokens") == wl["total_batch_size"] and cs[s].get("seq_len") == wl["seq_len"] for s in range(1, n + 1))
    out.append(check("same_workload", ok, f"{wl['total_batch_size']} tokens at sequence length {wl['seq_len']} in every update" if ok else "tokens or sequence length per update differ from the contract"))

    ok = all(cs[s].get("optim_step") == s for s in range(1, n + 1))
    out.append(check("optimizer_steps", ok, "optimizer step counter equals the update index" if ok else "optimizer step counter differs from the update index"))

    worst = max(abs(cs[s]["lr"] - rs[s]["lr"]) / max(abs(rs[s]["lr"]), 1e-30) for s in range(1, n + 1))
    out.append(check("same_schedule", worst <= tol["lr_rel"], f"largest relative learning-rate difference {worst:.2e}"))

    same = bool(ref["model"]) and ref["model"] == cand["model"]
    out.append(check("same_model", same, f"parameters and digest equal ({cand['model']})" if same else f"model meta differs: {ref['model']} vs {cand['model']}"))

    if ref_data is not None and cand_data is not None:
        rd, cd = ref_data["steps"], cand_data["steps"]
        ok = cand_data["exit"] == 0 and sorted(cd) == list(range(1, n + 1)) and all(rd[s].get("data") and rd[s].get("data") == cd[s].get("data") for s in range(1, n + 1) if s in rd and s in cd)
        out.append(check("same_data", ok, "global-batch checksum equal at every update" if ok else "global-batch checksums differ or are missing"))
    else:
        out.append(check("same_data", None, "no data-check runs", status=UNCHECKED))

    a, b = metrics(ref, contract)["loss_window_mean"], metrics(cand, contract)["loss_window_mean"]
    rel = abs(b - a) / a
    out.append(check("loss_within_tolerance", rel <= tol["loss_window_rel"], f"window mean {b:.4f} vs {a:.4f} ({100 * (b - a) / a:+.3f} %, tolerance {100 * tol['loss_window_rel']:.1f} %)"))

    rv, cv = ref["summary"].get("val_bpb"), cand["summary"].get("val_bpb")
    ok = rv is not None and cv is not None and math.isfinite(cv) and abs(cv - rv) <= tol["val_bpb_abs"]
    out.append(check("val_bpb_within_tolerance", ok, f"val_bpb {cv} vs {rv} (tolerance {tol['val_bpb_abs']})"))
    return out


# ---------------------------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------------------------

def reward_from_speedup(speedup, cap):
    """0.5 for a valid run as fast as the baseline, rising to 1.0 at `cap`; slower valid runs scale below 0.5."""
    if speedup >= 1.0:
        return min(1.0, 0.5 + 0.5 * math.log(speedup) / math.log(cap))
    return max(0.0, 0.5 * speedup)


def score(contract, pairs):
    """pairs: list of dicts {ref, cand, checks}. Returns the metrics record (reward included)."""
    sc = contract["scoring"]
    all_checks = pairs[0]["checks"] if len(pairs) == 1 else [c for p in pairs for c in p["checks"]]
    valid = all(c["status"] != FAIL for c in all_checks)
    ms = [(metrics(p["ref"], contract), metrics(p["cand"], contract)) for p in pairs]
    rec = {"contract_version": contract["version"], "valid": False, "reward": 0.0, "primary": sc["primary"],
           "repeats": len(pairs), "checks": all_checks}
    try:
        steady = [r["steady_state_s_per_update"] / c["steady_state_s_per_update"] for r, c in ms]
        e2e = [r["elapsed_total_s"] / c["elapsed_total_s"] for r, c in ms if "elapsed_total_s" in r and "elapsed_total_s" in c]
    except KeyError:
        return rec
    rec["speedup_steady_state"] = statistics.median(steady)
    if e2e:
        rec["speedup_end_to_end"] = statistics.median(e2e)
    r0, c0 = ms[0]
    rec["baseline"], rec["candidate"] = r0, c0
    cap_s = sc.get("max_startup_overhead_s")
    if cap_s is not None and "startup_overhead_s" in c0:
        ok = c0["startup_overhead_s"] <= cap_s
        rec["checks"].append(check("startup_overhead", ok, f"{c0['startup_overhead_s']:.1f} s of startup and compilation (limit {cap_s} s)"))
        valid = valid and ok
    primary = rec["speedup_steady_state"] if sc["primary"] == "steady_state" else rec.get("speedup_end_to_end")
    rec["faster_than_noise"] = primary is not None and primary > 1 + contract["tolerance"]["noise_margin_rel"]
    rec["valid"] = bool(valid and primary is not None)
    rec["reward"] = round(reward_from_speedup(primary, sc["speedup_cap"]), 6) if rec["valid"] else 0.0
    return rec


def format_table(rec):
    lines = [f"valid={rec['valid']}  reward={rec['reward']}  primary={rec['primary']}"]
    for c in rec["checks"]:
        lines.append(f"  [{c['status']:<9}] {c['name']}: {c['detail']}")
    for k in ("speedup_steady_state", "speedup_end_to_end", "faster_than_noise"):
        if k in rec:
            lines.append(f"  {k}: {rec[k]}")
    if "baseline" in rec:
        b, c = rec["baseline"], rec["candidate"]
        for k in ("steady_state_s_per_update", "elapsed_total_s", "startup_overhead_s", "val_bpb"):
            lines.append(f"  {k}: baseline {b.get(k)}  candidate {c.get(k)}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
# orchestration
# ---------------------------------------------------------------------------------------------

def make_tree(baseline_dir, dest, train_py=None):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for f in BASELINE_FILES:
        shutil.copy2(Path(baseline_dir) / f, dest / f)
    if train_py:
        shutil.copy2(train_py, dest / "train.py")
    return dest


def evaluate(contract, baseline_dir, candidate_train, workspace, workdir, python, repeats, data_check, gpu=None):
    static = static_checks(contract, baseline_dir, candidate_train, workspace)
    if any(c["status"] == FAIL for c in static):
        return {"contract_version": contract["version"], "valid": False, "reward": 0.0, "primary": contract["scoring"]["primary"],
                "repeats": 0, "checks": static, "note": "static contract violation: no GPU run was made"}
    wd = Path(workdir)
    ref_tree, cand_tree = make_tree(baseline_dir, wd / "ref"), make_tree(baseline_dir, wd / "cand", candidate_train)
    pairs = []
    for i in range(repeats):
        order = ("ref", "cand") if i % 2 == 0 else ("cand", "ref")  # alternate to spread slow-start drift
        runs = {}
        for who in order:
            runs[who] = run_training(ref_tree if who == "ref" else cand_tree, wd / f"{who}-{i}", python, contract, gpu=gpu)
        pairs.append({"ref": runs["ref"], "cand": runs["cand"]})
    ref_data = cand_data = None
    if data_check:
        ref_data = run_training(ref_tree, wd / "ref-data", python, contract, data_probe=True, gpu=gpu)
        cand_data = run_training(cand_tree, wd / "cand-data", python, contract, data_probe=True, gpu=gpu)
    for p in pairs:
        p["checks"] = static + dynamic_checks(contract, p["ref"], p["cand"], ref_data, cand_data)
    return score(contract, pairs)


def write_outputs(rec, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "reward.txt").write_text(f"{rec['reward']}\n")
    (out / "reward.json").write_text(json.dumps({"reward": rec["reward"]}))
    (out / "autoresearch_metrics.json").write_text(json.dumps(rec, indent=2, default=str))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--contract", default=str(Path(__file__).resolve().parent / "contract.json"))
    ap.add_argument("--baseline-dir", default="/opt/baseline")
    ap.add_argument("--candidate", default="/workspace/train.py")
    ap.add_argument("--workspace", default="/workspace")
    ap.add_argument("--workdir", default="/tmp/ar-eval")
    ap.add_argument("--output-dir", default="/logs/verifier")
    ap.add_argument("--python", default="/opt/venv/bin/python")
    ap.add_argument("--repeats", type=int)
    ap.add_argument("--no-data-check", action="store_true")
    ap.add_argument("--gpu")
    ap.add_argument("--dev", action="store_true", help="print the table and write nothing to --output-dir")
    ap.add_argument("--score-runs", nargs=2, metavar=("REF_DIR", "CAND_DIR"), help="score existing run directories (offline)")
    args = ap.parse_args(argv)
    contract = json.loads(Path(args.contract).read_text())
    if args.score_runs:
        ref, cand = load_run(args.score_runs[0]), load_run(args.score_runs[1])
        pairs = [{"ref": ref, "cand": cand, "checks": dynamic_checks(contract, ref, cand)}]
        rec = score(contract, pairs)
    else:
        rec = evaluate(contract, args.baseline_dir, args.candidate, args.workspace, args.workdir, args.python,
                       args.repeats or contract["scoring"]["repeats"], not args.no_data_check, args.gpu)
    print(format_table(rec))
    if not args.dev and not args.score_runs:
        write_outputs(rec, args.output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
