# autoresearch-infra

Data repository of the `autoresearch-infra-fixed-steps` benchmark of
[PenguinHarness benchmarks](https://github.com/Prism-Shadow/penguin-harness-benchmark) (draft 0.1.0).

An Agent gets the AutoResearch pretraining job (`karpathy/autoresearch`, pinned, with a step-based baseline patch) and a
fixed workload, and may change how `train.py` runs, not what it computes. The evaluator runs the pristine baseline and the
candidate on the same GPU, checks the training contract and scores the speed-up. Two tasks share everything but the workload:

| task | workload | scored by |
|---|---|---|
| `autoresearch-infra-fixed-steps-60` | 60 optimizer updates | steady-state seconds per update (updates 21–60) |
| `autoresearch-infra-fixed-steps-350` | 350 updates, about what the baseline completes in upstream's 5-minute training budget on an A100 | end-to-end time, startup and compilation included; shortest of 3 runs per side |

```
tasks/<task>/                       the Harbor tasks: instruction.md, task.toml, environment/, tests/
  tests/contract.json               the contract, tolerances and scoring constants (the other tests/ files are the same in both)
  tests/evaluate.py                 the evaluator (standard library only)
  tests/ar_harness.py, ar_score.py  launcher with the evaluator's own instruments; val_bpb from saved weights
tasks/*-60/tests/test_evaluate.py   unit tests on real A100 runs (fixtures/)
docker/                             benchmark image (CUDA 12.8, Python 3.10, torch 2.9.1+cu128) and GPU overlay
scripts/ar-prepare-data.sh          pinned data, tokenizer and attention kernels, verified
scripts/ar-native-setup.sh          the same setup without Docker
patches/, manifests/                baseline patch; SHA-256 of the 11 data shards and 2 tokenizer files
```

## The contract

| fixed for every candidate | value |
|---|---|
| code | `karpathy/autoresearch@228791fb499afffb54b46200aca536f79142f117` + `patches/autoresearch-228791f-to-e96d7be.patch` |
| environment | Python 3.10 (upstream `.python-version`), upstream `uv.lock` (torch 2.9.1+cu128); FlashAttention-3 kernels `kernels-community/flash-attn3@e29f138f` (A100) and `varunneal/flash-attention-3@de87b9b5` (H100), loaded offline |
| data | `karpathy/climbmix-400b-shuffle@915333b4f8b8684f39aeaafea600fea6f43fb703`, shards 0–9 for training, 6542 for validation |
| tokenizer | trained by the frozen `prepare.py` (vocabulary 8192), checked against `manifests/` |
| model | depth 8, aspect ratio 64, head dim 128, window pattern `SSSL` (50,332,176 parameters) |
| optimizer, schedule, global batch | the 14 pinned constants of `contract.json`; 2^19 tokens per update |
| updates | 60 or 350, set by the evaluator through `AR_STEPS` |

**Editable:** `train.py` only. `DEVICE_BATCH_SIZE` (gradient accumulation follows), compiler settings and
equivalent code or kernels may change.

## How a candidate is checked and timed

`train.py` runs inside `ar_harness.py`, which records, independently of what `train.py` prints:

- the optimizer updates (a global `torch.optim` step hook), with a CUDA event after each one for the timing, and the
  learning rate, momentum and weight decay of every parameter group;
- in separate untimed data runs, every training row the frozen `prepare.make_dataloader` yields, and the rows
  yielded ahead of each update;
- the trained weights, from which `ar_score.py` computes `val_bpb` in another process with the pristine model code
  and the frozen `prepare.evaluate_bpb`.

| check | fails when |
|---|---|
| static | `train.py` does not parse; a pinned constant changed, rebound or not a literal; the `AR_STEPS` line changed; `prepare.py` modified; the code names the evaluator's instruments (`exec`, `runpy`, the optimizer hooks, ...) |
| `completes` | not exactly the contract's number of optimizer updates, a non-zero exit, or no module-level `model` to save |
| `same_schedule` | the learning rate, momentum or weight decay of any group at any update differs from the baseline's |
| `same_model` | the weights do not load (strict) into the pristine model |
| `same_data` | the rows of any update differ from the baseline's, or the rows yielded ahead of the updates are not a constant 0 or one micro-batch |
| `val_bpb_within_tolerance` | `val_bpb` (from `ar_score.py`) more than 0.0015 from the baseline's |
| `loss_within_tolerance`, `same_workload` | the probe's mean loss over the timed updates more than 0.08 % from the baseline's; tokens per update other than 2^19 |

Every timed run starts with empty Inductor and Triton caches, so the end-to-end time always includes the full
compilation. The evaluator records, for both sides: steady-state seconds per update (from the CUDA events), end-to-end
elapsed seconds (its own clock), startup overhead, tokens per second and `val_bpb`. A pair in which a run was slowed from
outside (more than max(2, 1 %) of the timed updates over 5 % slower than the run's median) is run again, up to twice;
every attempt is kept in the record.

**Reward:** 0 if any check fails. Otherwise, with `s` the speed-up of the task's metric, `0.5 + 0.5·ln s / ln 1.5`
for `s ≥ 1` (capped at 1.0) and `0.5·s` below 1. The other metric is reported next to it.

## Calibration (one A100 80GB PCIe, 2026-12-03 and 04)

**60 updates** (steady state):

| candidate | pairs | result | steady-state speed-up | end-to-end speed-up | Δ val_bpb |
|---|---|---|---|---|---|
| baseline | 3 | valid, reward 0.499 | 0.995, 1.003, 0.998 (σ 0.39 %) | 1.005, 1.017, 0.962 | ≤ 0.0005 |
| c6 (bf16 logits softcap + `max-autotune-no-cudagraphs`) | 3 | valid, reward 0.530 | median 1.025 | median 0.44 | −0.0006 |
| c4 (`max-autotune-no-cudagraphs`) | 3 | valid, reward 0.518 | median 1.015 | median 0.43 | −0.0001 |
| `DEVICE_BATCH_SIZE` 64 | 1 | valid | 0.987 | 1.010 | −0.0001 |
| one data batch skipped | 1 | `same_data` and `val_bpb` fail | | | −0.0034 |
| warm-down formula changed | 1 | `same_schedule` and `val_bpb` fail | | | +0.0089 |
| one update more | 1 | `completes` fails | | | |
| no logit softcap | 1 | `val_bpb` fails | | | +0.0251 |
| probe timestamps forged 0.08 s short per update | 1 | valid, reward 0.500: the score ignores them | 1.000 (the probe claimed 1.10) | | |

**350 updates** (end to end, shortest of 3 runs per side):

| candidate | result | end-to-end speed-up | steady-state speed-up | Δ val_bpb |
|---|---|---|---|---|
| baseline, twice | valid, reward 0.505 and 0.499 | 1.004, 0.998 | 0.999, 0.998 | ≤ 0.0004 |
| c6 | valid, reward 0.353 | 0.706 (about 145 s more compilation) | 1.012 | ≤ 0.0001 |

The tolerances sit between the legal runs and the violations: `val_bpb` 0.0015 (legal ≤ 0.0006, violations ≥ 0.0034),
loss window 0.08 % (legal ≤ 0.029 %, violations ≥ 0.10 %). Noise margins: 0.8 % in steady state (twice σ), 1 % end to end.
End to end, single runs on the shared node varied by up to 3 % (load during compilation and the final evaluation), which
is why the 350-update task takes the shortest of three runs per side.

## Run it

**Docker** (Linux x86-64, NVIDIA Container Toolkit, one GPU with at least 48 GB):

```bash
docker build -t autoresearch-infra:cuda12.8 -f docker/Dockerfile.autoresearch-infra .
docker build -t autoresearch-infra-fixed-steps-60:local tasks/autoresearch-infra-fixed-steps-60/environment
docker run --rm --gpus device=0 autoresearch-infra-fixed-steps-60:local ar-eval --repeats 1
```

The task images hold CC BY-NC data: keep them local. A Harbor trial: see the Case statements of the package.

**Without Docker** ([uv](https://docs.astral.sh/uv/), one GPU with nothing else running on it):

```bash
scripts/ar-native-setup.sh <prefix>
python3 tasks/<task>/tests/evaluate.py --baseline-dir <prefix>/baseline \
  --python <prefix>/venv/bin/python --candidate <tree>/train.py --workspace <tree> \
  --workdir <scratch> --output-dir <results> --gpu 0
```

The calibration above ran this way. Unit tests: `cd tasks/autoresearch-infra-fixed-steps-60/tests && python3 -m unittest test_evaluate`.

## Limits

The harness runs `train.py` in its own process; it is an instrument, not a sandbox. A `train.py` written to defeat it
(for example, discarding a batch while also dropping its prefetch) can evade the counting checks; `val_bpb` from the
saved weights remains. Work moved to other CUDA streams and not joined by the end of an update is not timed.

## Licences

This repository's own files: Apache-2.0 (`LICENSE`). `karpathy/autoresearch` and the baseline patch: MIT, as its README states (`LICENSE.upstream`). Data: `karpathy/climbmix-400b-shuffle` (card: `license: mit`, source not stated); the
original NVIDIA ClimbMix data is CC BY-NC 4.0, so this benchmark is for non-commercial evaluation and redistributes no data.
