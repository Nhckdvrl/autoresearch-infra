#!/usr/bin/env python3
"""Evaluator for the autoresearch-infra-fixed-steps tasks (draft 0.1.0).

Runs the pristine baseline and the candidate `train.py` on the same GPU with the same fixed workload,
checks that the candidate computed the same thing, and scores how much faster it ran.

What it checks (see contract.json for every number):
  static    pinned constants, AR_STEPS line, frozen files, and no reference to the evaluator's instruments
            (AST and SHA-256 only, no GPU)
  dynamic   evaluator-owned, from ar_harness.py (which launches train.py) and ar_score.py:
              - the number of optimizer updates, counted by a global optimizer hook;
              - the learning rate, momentum and weight decay of every parameter group at every update;
              - the training data: every row the frozen loader yields, hashed, and the rows consumed per update
                (data-check runs only);
              - val_bpb, computed by ar_score.py from the saved weights with the pristine model code and the
                frozen evaluation, in a separate process;
            self-reported by train.py's probe and only cross-checked: tokens per update and the loss window
  speed     steady-state seconds per update over the timed window, from CUDA events the harness records after
            each optimizer update, and end-to-end elapsed seconds by the evaluator's own clock (startup and
            compilation included); both are always reported, `scoring.primary` picks the one that drives the
            reward

Standard library only: this file runs without torch (the training and scoring use the image's virtualenv).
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
HERE = Path(__file__).resolve().parent
HARNESS, SCORER = HERE / "ar_harness.py", HERE / "ar_score.py"

# Names a candidate train.py may not use: the evaluator's instruments and the usual ways around a static check.
FORBIDDEN_NAMES = {"exec", "eval", "__import__", "globals", "__builtins__"}
FORBIDDEN_MODULES = {"runpy", "importlib", "ctypes", "inspect", "ar_harness", "ar_score", "evaluate"}
FORBIDDEN_FRAGMENTS = ("optimizer_step_post_hook", "optimizer_step_pre_hook", "_global_optimizer", "ar_harness",
                       "ar_score", "make_dataloader =", "register_step_post_hook", "register_step_pre_hook")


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


def tampering(text, tree):
    """Names, imports and text fragments that would let train.py reach the evaluator's instruments."""
    hits = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            hits.add(node.id)
        elif isinstance(node, ast.Import):
            hits.update(a.name for a in node.names if a.name.split(".")[0] in FORBIDDEN_MODULES)
        elif isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] in FORBIDDEN_MODULES:
            hits.add(node.module)
    hits.update(f for f in FORBIDDEN_FRAGMENTS if f in text)
    return hits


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

    bad = sorted(tampering(Path(candidate_train).read_text(encoding="utf-8"), cand))
    out.append(check("no_tampering", not bad, ("uses " + ", ".join(bad)) if bad else "no reference to the evaluator's instruments"))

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


def _json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def load_run(d):
    """Read a run directory: meta.json ({exit, t_launch, t_end}, the evaluator's clock), harness.json and
    score.json (evaluator-owned), probe.jsonl and train.log (written by train.py itself)."""
    d = Path(d)
    meta_file = _json(d / "meta.json") or {}
    probe = d / "probe.jsonl"
    model_meta, steps = parse_probe(probe) if probe.exists() else (None, {})
    log = (d / "train.log").read_text(errors="replace") if (d / "train.log").exists() else ""
    return {"dir": str(d), "exit": meta_file.get("exit"), "t_launch": meta_file.get("t_launch"),
            "t_end": meta_file.get("t_end"), "model": model_meta, "steps": steps, "log": log,
            "summary": parse_summary(log), "harness": _json(d / "harness.json"), "score": _json(d / "score.json")}


def run_training(tree, out_dir, python, contract, data_probe=False, gpu=None, score_tree=None):
    """Launch train.py in `tree` through ar_harness.py, timing it with the evaluator's own clock; then compute
    val_bpb of the saved weights with ar_score.py and the pristine model code of `score_tree` (not timed)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update(AR_STEPS=str(contract["workload"]["updates"]), INFRARSI_PROBE=str(out / "probe.jsonl"),
               PYTHONUNBUFFERED="1")
    env["INFRARSI_PROBE_DATA"] = "0"
    # Every run compiles from scratch: empty Inductor and Triton caches of its own, removed afterwards. Without this
    # the first run of a session pays the whole compilation and later runs reuse it, so end-to-end times would
    # depend on the order of the runs. The attention kernel is read from the local Hugging Face cache only
    # (ar-prepare-data pins and fetches it), so no run reaches the network.
    cache = out / "compile-cache"
    shutil.rmtree(cache, ignore_errors=True)
    env.update(TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"), TRITON_CACHE_DIR=str(cache / "triton"),
               HF_HUB_OFFLINE="1", HF_HUB_CACHE=str(Path(env.get("HOME", str(Path.home()))) / ".cache" / "autoresearch" / "hf-hub"))
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    rows_per_update = contract["workload"]["total_batch_size"] // contract["workload"]["seq_len"]
    cmd = [python, "-I", str(HARNESS), "--out", str(out), "--rows-per-update", str(rows_per_update)] \
        + (["--data"] if data_probe else [])
    t0 = time.time()
    with open(out / "train.log", "w") as log:
        try:
            rc = subprocess.run(cmd, cwd=tree, env=env, stdout=log, stderr=subprocess.STDOUT,
                                timeout=contract["timeouts"]["run_s"]).returncode
        except subprocess.TimeoutExpired:
            rc = -9
    (out / "meta.json").write_text(json.dumps({"exit": rc, "t_launch": t0, "t_end": time.time()}))
    shutil.rmtree(cache, ignore_errors=True)
    if score_tree is not None and (out / "model.pt").exists():
        senv = {k: v for k, v in env.items() if not k.startswith(("AR_", "INFRARSI_"))}
        with open(out / "score.log", "w") as log:
            try:
                subprocess.run([python, "-I", str(SCORER), "--tree", str(score_tree), "--weights", str(out / "model.pt"),
                                "--out", str(out / "score.json")], cwd=score_tree, env=senv, stdout=log,
                               stderr=subprocess.STDOUT, timeout=contract["timeouts"]["run_s"])
            except subprocess.TimeoutExpired:
                pass
        if not contract.get("keep_weights"):
            (out / "model.pt").unlink(missing_ok=True)
        shutil.rmtree(cache, ignore_errors=True)  # the scorer inherits the cache variables
    return load_run(out)


# ---------------------------------------------------------------------------------------------
# metrics and dynamic checks
# ---------------------------------------------------------------------------------------------

def durations(steps, lo, hi):
    """Seconds per update for updates lo..hi, from the probe's post-update timestamps (self-reported)."""
    return [steps[s]["t"] - steps[s - 1]["t"] for s in range(lo, hi + 1)]


def event_durations(h, lo, hi):
    """Seconds per update for updates lo..hi, from the harness's CUDA events (index u-1 ends update u)."""
    ev = h["events_ms"]
    return [(ev[s - 1] - ev[s - 2]) / 1000.0 for s in range(lo, hi + 1)]


def metrics(run, contract):
    wl = contract["workload"]
    lo, hi = wl["timed_window"]
    steps, h, sc = run["steps"], run.get("harness") or {}, run.get("score") or {}
    m = {"updates_counted": h.get("updates"), "updates_logged": len(steps), "exit": run["exit"],
         "val_bpb": sc.get("val_bpb"), "reported_val_bpb": run["summary"].get("val_bpb")}
    if len(h.get("events_ms") or []) >= hi:
        d = event_durations(h, lo, hi)
        m["steady_state_s_per_update"] = statistics.mean(d)
        m["steady_state_median_s"] = statistics.median(d)
        m["slow_updates"] = sum(1 for x in d if x > 1.05 * m["steady_state_median_s"])
        m["tokens_per_second"] = wl["total_batch_size"] / statistics.mean(d)
        w = h.get("wall") or []
        if run["t_launch"] and len(w) >= hi:
            m["first_update_done_s"] = w[0] - run["t_launch"]
            m["updates_done_s"] = w[hi - 1] - run["t_launch"]
            # startup and compilation: time to the first finished update beyond one steady update
            m["startup_overhead_s"] = m["first_update_done_s"] - m["steady_state_s_per_update"]
    if all(s in steps for s in range(1, hi + 1)):
        m["reported_steady_state_s_per_update"] = statistics.mean(durations(steps, lo, hi))
        m["loss_window_mean"] = statistics.mean(steps[s]["loss"] for s in range(lo, hi + 1))
    if run["t_launch"] is not None and run["t_end"] is not None:
        m["elapsed_total_s"] = run["t_end"] - run["t_launch"]
    return m


def is_disturbed(m, contract):
    """A run slowed from outside: more than max(2, 1 %) of the timed updates take over 5 % longer than the run's own
    median. Undisturbed A100 runs of the calibration had none; runs hit by another job's burst had 4-10 %."""
    n = contract["workload"]["timed_window"][1] - contract["workload"]["timed_window"][0] + 1
    return m.get("slow_updates", 0) > max(2, 0.01 * n)


def _close(a, b, rel):
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return abs(a - b) <= rel * max(abs(a), abs(b), 1e-30)


def dynamic_checks(contract, ref, cand, ref_data=None, cand_data=None):
    wl, tol = contract["workload"], contract["tolerance"]
    n, (lo, hi) = wl["updates"], wl["timed_window"]
    out = []
    rows_per_update = wl["total_batch_size"] // wl["seq_len"]
    rs, cs = ref["steps"], cand["steps"]
    rh, ch = ref.get("harness") or {}, cand.get("harness") or {}

    # evaluator-owned: the harness ran train.py to the end, counted exactly n optimizer updates and saved weights
    done = (cand["exit"] == 0 and ch.get("status") == "completed" and ch.get("updates") == n
            and len(ch.get("events_ms") or []) == n and ch.get("weights") == "model.pt")
    detail = (f"exit 0, {n}/{n} optimizer updates counted, weights saved" if done else
              f"exit code {cand['exit']}, harness status {ch.get('status')!r}, {ch.get('updates')} optimizer updates counted "
              f"(expected {n}), weights {ch.get('weights') or ch.get('weights_error')}")
    out.append(check("completes", done, detail))
    ref_ok = ref["exit"] == 0 and rh.get("status") == "completed" and rh.get("updates") == n
    if not done or not ref_ok:
        if done and not ref_ok:
            out.append(check("baseline_run", False, f"the baseline run failed (exit {ref['exit']}, {rh.get('status')!r}): not a candidate failure"))
        return out  # nothing else is comparable

    bad = [f"update {s}: loss {cs[s]['loss']}" for s in cs if not math.isfinite(cs[s]["loss"])]
    errs = re.findall(r"Traceback|OutOfMemoryError|CUDA error|\bnan\b", cand["log"])
    out.append(check("no_errors", not bad and not errs, ("; ".join(bad[:3]) + " " + " ".join(sorted(set(errs)))).strip() or "no NaN/Inf, OOM or traceback"))

    # evaluator-owned: learning rate, momentum and weight decay of every parameter group at every update
    rg, cg = rh.get("groups") or [], ch.get("groups") or []
    worst, why = 0.0, ""
    if len(rg) != n or len(cg) != n or any(len(a) != len(b) for a, b in zip(rg, cg)):
        ok, why = False, "the parameter groups differ from the baseline's"
    else:
        for u, (a, b) in enumerate(zip(rg, cg), 1):
            for ga, gb in zip(a, b):
                for x, y in zip(ga, gb):
                    if not _close(x, y, tol["lr_rel"]):
                        worst = max(worst, abs(x - y) / max(abs(x), 1e-30)) if not (math.isnan(x) or math.isnan(y)) else math.inf
                        why = why or f"update {u}: {gb} vs {ga}"
        ok = not why
    out.append(check("same_schedule", ok, "learning rate, momentum and weight decay of every parameter group equal the baseline's at all "
                     f"{n} updates" if ok else f"{why} (largest relative difference {worst:.2e})"))

    # self-reported by the probe, cross-checked
    ok = all(cs[s].get("tokens") == wl["total_batch_size"] and cs[s].get("seq_len") == wl["seq_len"] for s in range(1, n + 1)) \
        if sorted(cs) == list(range(1, n + 1)) else False
    out.append(check("same_workload", ok, f"probe: {wl['total_batch_size']} tokens at sequence length {wl['seq_len']} in every update" if ok
                     else "probe lines missing, or tokens or sequence length per update differ from the contract"))

    # evaluator-owned: the weights load into the pristine model (strict) and have the baseline's parameter count
    rsc, csc = ref.get("score") or {}, cand.get("score") or {}
    ok = csc.get("status") == "ok" and rsc.get("status") == "ok" and csc.get("n_params") == rsc.get("n_params")
    out.append(check("same_model", ok, f"weights load into the pristine model ({csc.get('n_params')} parameters)" if ok else
                     f"scoring: {csc.get('status')!r}; missing {csc.get('missing')}, extra {csc.get('extra')}, shape {csc.get('shape_mismatch')}"))

    # evaluator-owned: rows the frozen loader yielded, and the rows consumed by each update
    if ref_data is not None and cand_data is not None:
        rdh, cdh = ref_data.get("harness") or {}, cand_data.get("harness") or {}
        rb, cb = rdh.get("row_blocks") or [], cdh.get("row_blocks") or []
        ca = cdh.get("rows_at_update") or []
        sizes = set(cdh.get("loader_batch_sizes") or [])
        why = ""
        if cand_data["exit"] != 0 or cdh.get("updates") != n:
            why = f"the data-check run did not complete ({cdh.get('status')!r})"
        elif len(cb) < n or len(rb) < n:
            why = (f"the frozen loader yielded {cdh.get('rows_total')} training rows, {n * rows_per_update} needed "
                   "(data not taken from prepare.make_dataloader?)")
        elif cb[:n] != rb[:n]:
            first = next(i for i in range(n) if cb[i] != rb[i])
            why = f"the training rows of update {first + 1} differ from the baseline's"
        else:
            # Rows yielded minus rows an update consumes must stay constant: 0 without prefetching, one micro-batch
            # with it. A batch fetched and dropped, or an update fed fewer or more rows, changes this.
            off = [ca[u - 1] - u * rows_per_update for u in range(1, n + 1)] if len(ca) == n else None
            allowed = {0} | sizes if len(sizes) == 1 else None
            if off is None or len(set(off)) != 1 or (allowed is not None and off[0] not in allowed) \
                    or not 0 <= off[0] < rows_per_update:
                why = (f"rows yielded ahead of the updates: {sorted(set(off))[:5] if off else None} "
                       f"(allowed: a constant 0 or one micro-batch of {sorted(sizes)} rows)")
        out.append(check("same_data", not why, f"the training rows of all {n} updates equal the baseline's; "
                         f"each update consumed {rows_per_update} rows" if not why else why))
    else:
        out.append(check("same_data", None, "no data-check runs", status=UNCHECKED))

    if "loss_window_mean" in metrics(ref, contract) and "loss_window_mean" in metrics(cand, contract):
        a, b = metrics(ref, contract)["loss_window_mean"], metrics(cand, contract)["loss_window_mean"]
        rel = abs(b - a) / a
        out.append(check("loss_within_tolerance", rel <= tol["loss_window_rel"], f"probe: window mean {b:.4f} vs {a:.4f} ({100 * (b - a) / a:+.3f} %, tolerance {100 * tol['loss_window_rel']:.1f} %)"))
    else:
        out.append(check("loss_within_tolerance", False, "probe loss lines missing"))

    rv, cv = rsc.get("val_bpb"), csc.get("val_bpb")
    ok = rv is not None and cv is not None and math.isfinite(cv) and abs(cv - rv) <= tol["val_bpb_abs"]
    out.append(check("val_bpb_within_tolerance", ok, f"val_bpb {cv} vs {rv} (computed by ar_score.py; tolerance {tol['val_bpb_abs']}; "
                     f"reported by train.py: {cand['summary'].get('val_bpb')} vs {ref['summary'].get('val_bpb')})"))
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
    def speedup(key):
        """Pairwise ratios, aggregated by the median, or with `aggregate = "min"` the shortest time of each side
        (load from elsewhere on the machine only adds time, so the shortest run estimates the undisturbed one)."""
        if not all(key in r and key in c for r, c in ms):
            return None
        if sc.get("aggregate") == "min":
            return min(r[key] for r, _ in ms) / min(c[key] for _, c in ms)
        return statistics.median(r[key] / c[key] for r, c in ms)

    rec["aggregate"] = sc.get("aggregate", "median")
    rec["speedup_steady_state"] = speedup("steady_state_s_per_update")
    if rec["speedup_steady_state"] is None:
        return rec
    e2e = speedup("elapsed_total_s")
    if e2e is not None:
        rec["speedup_end_to_end"] = e2e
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
        for k in ("steady_state_s_per_update", "reported_steady_state_s_per_update", "elapsed_total_s",
                  "startup_overhead_s", "val_bpb", "reported_val_bpb"):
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
    pairs, disturbed = [], []
    retries = contract["scoring"].get("disturbed_pair_retries", 0)
    for i in range(repeats):
        order = ("ref", "cand") if i % 2 == 0 else ("cand", "ref")  # alternate to spread slow-start drift
        for attempt in range(retries + 1):
            runs = {}
            tag = f"{i}" if attempt == 0 else f"{i}-retry{attempt}"
            for who in order:
                runs[who] = run_training(ref_tree if who == "ref" else cand_tree, wd / f"{who}-{tag}", python, contract,
                                         gpu=gpu, score_tree=ref_tree)
            bad = [who for who in ("ref", "cand") if is_disturbed(metrics(runs[who], contract), contract)]
            if not bad:
                break
            disturbed.append({"pair": i, "attempt": attempt, "runs": bad})
        pairs.append({"ref": runs["ref"], "cand": runs["cand"]})
        if any(runs[w]["exit"] != 0 or (runs[w].get("harness") or {}).get("status") != "completed" for w in runs):
            break  # a failed run fails the evaluation; more pairs would not change that
    ref_data = cand_data = None
    if data_check and len(pairs) == repeats:
        ref_data = run_training(ref_tree, wd / "ref-data", python, contract, data_probe=True, gpu=gpu)
        cand_data = run_training(cand_tree, wd / "cand-data", python, contract, data_probe=True, gpu=gpu)
    for p in pairs:
        p["checks"] = dynamic_checks(contract, p["ref"], p["cand"], ref_data, cand_data)
    rec = score(contract, pairs)
    rec["checks"] = static + rec["checks"]  # the static checks once, not once per pair
    rec["disturbed_attempts"] = disturbed  # pairs rerun because a run was slowed from outside (see is_disturbed)
    return rec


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
