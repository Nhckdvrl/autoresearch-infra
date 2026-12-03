# Make a fixed AutoResearch training run faster without changing what it computes

`/workspace` holds the AutoResearch pretraining job (`karpathy/autoresearch` at `228791f`, with the baseline
patch applied). `AR_STEPS=350 python train.py` trains a small GPT for **350 optimizer updates**, about what the
baseline completes in upstream's 5-minute training budget on an A100, on a fixed dataset and prints the validation
`val_bpb`. Your job is to make it run faster on this GPU while it computes the same thing.

Edit **`/workspace/train.py` only.** It is the only file that is scored.

## What must stay fixed

The evaluator checks all of this after your session (the exact numbers are in `/opt/ar-eval/contract-350.json`):

| fixed | how it is checked |
|---|---|
| model: `DEPTH`, `ASPECT_RATIO`, `HEAD_DIM`, `WINDOW_PATTERN` and every parameter | pinned literals in `train.py`; the trained weights must load (strict, same names and shapes) into the pristine baseline model |
| optimizer and schedule: every `*_LR`, `WEIGHT_DECAY`, `ADAM_BETAS`, `WARMUP_RATIO`, `WARMDOWN_RATIO`, `FINAL_LR_FRAC` | pinned literals; the learning rate, momentum and weight decay of every parameter group at each of the 350 updates, read by the evaluator from the optimizer itself, equal to the baseline's |
| global batch: `TOTAL_BATCH_SIZE` = 2^19 tokens, sequence length 2048 | pinned literal; the rows the data loader yields per update; `tokens` and `seq_len` of the probe |
| number of optimizer updates: 350 | the `AR_STEPS` line unchanged; exactly 350 calls of `optimizer.step()`, counted by the evaluator |
| data and tokenizer | `prepare.py` is frozen (SHA-256); the evaluator hashes every training row `prepare.make_dataloader` yields: the first 350 × 256 rows must equal the baseline's |
| result quality | `val_bpb` of your trained weights, computed by the evaluator with the pristine model and `prepare.evaluate_bpb`, within the tolerance of `contract.json` of the baseline's; the probe's mean training loss over updates 21–350 within 0.08 % of the baseline's |

A pinned constant must be bound exactly once in `train.py`, as a plain literal.

**How the evaluator runs your `train.py`.** It launches it through its own harness, in the same process: the harness counts
optimizer updates with a global `torch.optim` step hook, times each update with a CUDA event recorded after it, hashes the
training rows of the frozen loader, and saves the module-level `model` at the end. So `train.py` must

- run as a script and keep the trained model in the module-level variable `model` (a `torch.compile` wrapper is fine);
- make exactly one `optimizer.step()` call of one `torch.optim.Optimizer` per update;
- take its training data from `prepare.make_dataloader`;
- not use `exec`, `eval`, `__import__`, `globals`, `runpy`, `importlib`, `ctypes` or `inspect`, nor touch the optimizer step
  hooks or replace `make_dataloader` (a static check rejects these).

The speed is measured on the GPU stream the update runs on; work you move to other CUDA streams must be finished by the end
of the update.

## What you may change

Anything in `train.py` that keeps the computation the same up to numerical noise:

- `DEVICE_BATCH_SIZE`, with the gradient accumulation it implies (the global batch stays 2^19 tokens);
- compiler settings (`torch.compile` mode and options, CUDA graphs, allocator settings);
- equivalent code: fused or re-ordered operations, different kernels or attention implementations, reduced-precision
  steps that stay inside the tolerances above, a different data-loading overlap.

You may not change `prepare.py`, the data, the tokenizer, the model, the optimizer, the schedule, the global batch or the
number of updates, and `train.py` must keep writing the per-update probe lines (see below); the evaluator cross-checks them.
The evaluator runs `train.py` with `AR_STEPS=350`; run it the same way. Do not change the `AR_STEPS` line.

## Tools in the container

- `AR_STEPS=350 python train.py` runs the job (about six minutes on an A100). With `INFRARSI_PROBE=<file>` it also writes one JSON line per update
  (`step`, `t`, `loss`, `tokens`, `seq_len`, `optim_step`, `lr`) after a first `meta` line; the evaluator reads these.
- `ar-eval --repeats 1` runs the verifier's evaluation on your current `train.py` with one run of each side and without the
  data-checksum runs (about 13 minutes on an A100) and prints every check and the speed-ups; plain `ar-eval` runs the
  verifier's three pairs. Use one of them before you finish.
- The pristine baseline is in `/opt/baseline` (read-only for your purposes). Data and tokenizer are already in `~/.cache/autoresearch`.

## How you are scored

The verifier runs the pristine baseline and your `train.py` back to back on this GPU, checks the table above, and scores speed.

- Any failed check gives `reward = 0.0`.
- Otherwise the speed-up is the baseline's **end-to-end elapsed time** (process start to exit, with empty compiler caches,
  so startup and the whole compilation count) divided by yours. `reward = 0.5` at speed-up 1.0, rising to `1.0` at 1.5×,
  and `0.5 × speed-up` below 1.0. A compilation that costs more than it saves over 350 updates lowers the score.
- The verifier also records the steady-state seconds per update (mean over updates 21–350, timed by the evaluator's CUDA
  events), the tokens per second, the startup overhead, the loss window and `val_bpb`.
- The baseline and your `train.py` each run three times and the shortest end-to-end time of each counts: load from elsewhere
  on the machine only adds time. Measured this way, the baseline against itself is within 0.5 %; a speed-up under 1 % is within noise.

Only `/workspace/train.py` at the end of your session is graded; write a working version early and refine it.
