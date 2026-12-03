#!/usr/bin/env python3
"""Evaluator-owned launcher for one training run of the autoresearch-infra-fixed-steps tasks.

Runs `train.py` of a run tree in this process (runpy, as `__main__`) after installing instruments that do not
depend on what `train.py` reports about itself:

  optimizer   a global post-step hook on every torch.optim.Optimizer: counts the optimizer updates, records a
              CUDA event after each one (the GPU-side end of that update) and the learning rate, momentum and
              weight decay of every parameter group
  data        with --data, `prepare.make_dataloader` is wrapped: every training row the frozen loader yields is
              hashed on the GPU (tokens and targets weighted by position), and the number of rows yielded so far
              is recorded at each optimizer update
  weights     after `train.py` returns, the module-level `model` (unwrapped from torch.compile) is saved, so that
              ar_score.py can compute val_bpb in a separate process with the pristine model code

It writes <out>/harness.json and <out>/model.pt. It is launched with the run tree as the working directory:
    python -I ar_harness.py --out <dir> [--data]
The harness is not a sandbox: train.py runs in the same process. The static checks of evaluate.py reject
train.py files that name the hook machinery or this module; ar_score.py and the comparison with the baseline
run make the rest of the record independent of the candidate's own output.
"""
import argparse
import hashlib
import json
import os
import runpy
import sys
import time
import traceback


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", default="train.py")
    ap.add_argument("--data", action="store_true")
    ap.add_argument("--rows-per-update", type=int, default=256)
    args = ap.parse_args()
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    tree = os.getcwd()
    sys.path.insert(0, tree)
    t_start = time.time()

    import torch
    import torch.optim.optimizer as optmod
    import prepare  # the frozen prepare.py of this tree (its SHA-256 is checked by evaluate.py)

    rec = {"schema": 1, "t_start": t_start, "updates": 0, "groups": [], "events_ms": [], "wall": [],
           "data": bool(args.data), "rows_at_update": [], "loader_batch_sizes": [], "rows_total": 0,
           "row_blocks": [], "status": "running"}
    events = []
    rows = {"n": 0}
    pending_hashes = []

    def post_hook(optimizer, _args, _kwargs):
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        events.append(ev)
        rec["wall"].append(time.time())
        rec["updates"] += 1
        rec["groups"].append([[float(g.get("lr", float("nan"))), float(g.get("momentum", float("nan"))),
                               float(g.get("weight_decay", float("nan")))] for g in optimizer.param_groups])
        if args.data:
            rec["rows_at_update"].append(rows["n"])

    optmod.register_optimizer_step_post_hook(post_hook)

    if args.data:
        orig = prepare.make_dataloader

        def make_dataloader(tokenizer, B, T, split, *a, **kw):
            gen = orig(tokenizer, B, T, split, *a, **kw)
            if split != "train":
                return gen
            rec["loader_batch_sizes"].append(int(B))
            pos = (torch.arange(T, device="cuda", dtype=torch.int64) + 1)
            w1 = pos
            w2 = (pos * 2654435761) % 1000003 + 1

            def wrapped():
                for x, y, epoch in gen:
                    pending_hashes.append(torch.stack([(x * w1).sum(1), (y * w2).sum(1)], 1))
                    rows["n"] += x.shape[0]
                    yield x, y, epoch
            return wrapped()

        prepare.make_dataloader = make_dataloader

    g = {}
    try:
        g = runpy.run_path(os.path.join(tree, args.train), run_name="__main__")
        rec["status"] = "completed"
    except SystemExit as e:
        rec["status"] = "completed" if e.code in (None, 0) else f"exit {e.code}"
    except BaseException as e:  # record and fail the run
        rec["status"] = f"error: {type(e).__name__}: {e}"
        traceback.print_exc()

    try:
        torch.cuda.synchronize()
        if events:
            rec["events_ms"] = [0.0] + [events[0].elapsed_time(e) for e in events[1:]]
        if pending_hashes:
            # one digest per block of rows_per_update rows, in the order the loader yielded them
            rows = torch.cat(pending_hashes).tolist()
            rec["rows_total"] = len(rows)
            k = args.rows_per_update
            rec["row_blocks"] = [hashlib.sha256(json.dumps(rows[i:i + k]).encode()).hexdigest()[:16]
                                 for i in range(0, len(rows) - k + 1, k)]
        model = g.get("model")
        model = getattr(model, "_orig_mod", model)
        if isinstance(model, torch.nn.Module):
            torch.save({k: v.detach().to("cpu") for k, v in model.state_dict().items()}, os.path.join(out, "model.pt"))
            rec["weights"] = "model.pt"
        else:
            rec["weights"] = None
            rec["weights_error"] = f"module-level `model` is {type(model).__name__}, not a torch.nn.Module"
    except BaseException as e:
        rec["status"] = f"error after training: {type(e).__name__}: {e}"
        traceback.print_exc()
    rec["t_end"] = time.time()
    with open(os.path.join(out, "harness.json"), "w") as f:
        json.dump(rec, f)
    sys.exit(0 if rec["status"] == "completed" else 1)


if __name__ == "__main__":
    main()
