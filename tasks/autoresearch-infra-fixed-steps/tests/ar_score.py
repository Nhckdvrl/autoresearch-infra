#!/usr/bin/env python3
"""Compute val_bpb of saved weights with the pristine baseline model and the frozen evaluation.

    python -I ar_score.py --tree <pristine baseline tree> --weights <model.pt> --out <score.json>

The model code comes from the baseline `train.py` of --tree: its module-level statements up to the setup section
(`t_start = time.time()`: imports, attention kernel selection, model classes, hyperparameters) and the
`build_model_config` function are executed here; nothing of the candidate's `train.py` is. The weights must load
into that model with `strict=True`, and `prepare.evaluate_bpb` (frozen) computes val_bpb in eager mode under the
same bfloat16 autocast the baseline uses. The baseline's own weights go through the same path, so the two numbers
are computed identically.
"""
import argparse
import ast
import json
import os
import sys
import time


def reference_namespace(tree):
    src_path = os.path.join(tree, "train.py")
    mod = ast.parse(open(src_path, encoding="utf-8").read(), src_path)
    head, build = [], None
    for node in mod.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "t_start" for t in node.targets):
            break
        head.append(node)
    for node in mod.body:
        if isinstance(node, ast.FunctionDef) and node.name == "build_model_config":
            build = node
    if build is None:
        raise RuntimeError("build_model_config not found in the baseline train.py")
    ns = {"__name__": "ar_reference_model", "__file__": src_path}
    exec(compile(ast.Module(body=head + [build], type_ignores=[]), src_path, "exec"), ns)
    return ns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=128)
    args = ap.parse_args()
    t0 = time.time()
    rec = {"schema": 1, "weights": args.weights}
    try:
        tree = os.path.abspath(args.tree)
        sys.path.insert(0, tree)
        os.chdir(tree)
        ns = reference_namespace(tree)
        torch = ns["torch"]
        tokenizer = ns["Tokenizer"].from_directory()
        ns["vocab_size"] = tokenizer.get_vocab_size()
        config = ns["build_model_config"](ns["DEPTH"])
        with torch.device("meta"):
            model = ns["GPT"](config)
        model.to_empty(device="cuda")
        model.init_weights()
        ref_shapes = {k: (tuple(v.shape), str(v.dtype)) for k, v in model.state_dict().items()}
        sd = torch.load(args.weights, map_location="cpu", weights_only=True)
        got_shapes = {k: (tuple(v.shape), str(v.dtype)) for k, v in sd.items()}
        missing = sorted(set(ref_shapes) - set(got_shapes))
        extra = sorted(set(got_shapes) - set(ref_shapes))
        shape = sorted(k for k in set(ref_shapes) & set(got_shapes) if ref_shapes[k][0] != got_shapes[k][0])
        dtype = sorted(k for k in set(ref_shapes) & set(got_shapes) if ref_shapes[k][1] != got_shapes[k][1])
        rec.update(missing=missing[:20], extra=extra[:20], shape_mismatch=shape[:20], dtype_mismatch=dtype[:20],
                   n_tensors=len(sd), n_params=int(sum(v.numel() for v in sd.values())))
        if missing or extra or shape:
            rec["status"] = "weights do not fit the baseline model"
        else:
            model.load_state_dict(sd, strict=True)
            model.eval()
            autocast = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
            with torch.no_grad(), autocast:
                rec["val_bpb"] = float(ns["evaluate_bpb"](model, tokenizer, args.batch_size))
            rec["status"] = "ok"
    except BaseException as e:
        rec["status"] = f"error: {type(e).__name__}: {e}"
    rec["seconds"] = time.time() - t0
    with open(args.out, "w") as f:
        json.dump(rec, f)
    print(json.dumps(rec))
    return 0 if rec.get("status") == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
