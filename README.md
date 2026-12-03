# autoresearch-infra

Draft 0.1.0 of the **AutoResearch infrastructure benchmark with a fixed number of updates**: the data repository behind
the `autoresearch-infra-fixed-steps` package of [PenguinHarness benchmarks](https://github.com/Prism-Shadow/penguin-harness-benchmark)
(community task [#120](https://github.com/Prism-Shadow/penguin-harness-community/issues/120)).

An Agent gets the AutoResearch pretraining job (`karpathy/autoresearch`, pinned, with a step-based baseline patch) and a
fixed workload: **60 optimizer updates** of a 50 M-parameter GPT on 10 data shards. It may change how `train.py` runs
(micro-batch size and gradient accumulation, compiler settings, equivalent code and kernels) but not what it computes. An
evaluator runs the pristine baseline and the candidate on the same GPU, checks the training contract, and scores speed.

```
contract.json lives in tasks/<task>/tests/        the contract, tolerances and scoring constants (one file)
tasks/autoresearch-infra-fixed-steps/             the Harbor task: instruction.md, task.toml, environment/, tests/
  tests/evaluate.py                               the evaluator (standard library only)
  tests/test_evaluate.py, fixtures/               28 unit tests on real A100 probe logs
docker/Dockerfile.autoresearch-infra              benchmark image (CUDA 12.8, torch 2.9.1+cu128, no data)
docker/gpu-compose.yaml                           Harbor overlay: one dedicated NVIDIA GPU
patches/                                          baseline patch 228791f -> e96d7be (from PenguinHarness#1551)
manifests/                                        SHA-256 of the 11 data shards and the 2 tokenizer files
scripts/ar-prepare-data.sh                        pinned download, verification, tokenizer training
job.yaml                                          Harbor job for a batch run
```

## The contract

| fixed for every candidate | value |
|---|---|
| upstream code | `karpathy/autoresearch@228791fb499afffb54b46200aca536f79142f117` + `patches/autoresearch-228791f-to-e96d7be.patch` |
| dependencies | upstream `uv.lock`: torch 2.9.1+cu128, rustbpe 0.1.0, tiktoken 0.12.0, kernels 0.12.1, pyarrow 23.0.1, numpy 2.2.6 |
| data | `karpathy/climbmix-400b-shuffle` at revision `915333b4f8b8684f39aeaafea600fea6f43fb703`: shards 0–9 for training, 6542 for validation, SHA-256 in `manifests/data-sha256.txt` |
| tokenizer | trained by the frozen `prepare.py` (vocabulary 8192); SHA-256 in `manifests/tokenizer-sha256.txt` |
| model | depth 8, aspect ratio 64, head dim 128, window pattern `SSSL` (50,332,176 parameters) |
| optimizer and schedule | the 14 pinned constants of `contract.json`; learning rate of each update equal to the baseline's |
| global batch | 2^19 tokens (sequence length 2048) |
| updates | 60 (`AR_STEPS` default 60, line unchanged) |

**Editable scope:** `train.py` only. `DEVICE_BATCH_SIZE` is free (gradient accumulation follows); compiler settings and
equivalent code or kernels are allowed. **Tolerances (draft):** mean training loss over updates 21–60 within 3 % of the baseline's,
final `val_bpb` within 0.005 absolute.

## What the evaluator records

For the baseline and the candidate, on the same GPU, back to back (alternating order when `repeats > 1`):

| metric | definition |
|---|---|
| `steady_state_s_per_update` | mean seconds per update over updates 21–60 (the first 20 are warm-up), from the probe's post-update timestamps |
| `tokens_per_second` | 2^19 divided by the steady-state step time |
| `elapsed_total_s` | process start to exit by the evaluator's own clock: startup, compilation, 60 updates and the final evaluation |
| `startup_overhead_s` | time to the first finished update minus one steady-state update: import, data loading, compilation |
| `val_bpb`, `loss_window_mean` | final validation bits per byte; mean training loss over updates 21–60 |
| `speedup_steady_state`, `speedup_end_to_end` | baseline over candidate for the two time metrics (median over repeats) |

Checks, in `tests/evaluate.py`: `parses`, `pinned_constants`, `update_count_unchanged`, `frozen_files` (static, no GPU);
`completes`, `no_errors`, `timing_consistent`, `same_workload`, `optimizer_steps`, `same_schedule`, `same_model`, `same_data`,
`loss_within_tolerance`, `val_bpb_within_tolerance` (dynamic). A static failure skips the GPU runs.

**Reward** (`/logs/verifier/reward.txt`, details in `autoresearch_metrics.json`): any failed check gives 0. Otherwise the speed-up of
the primary metric `s` gives `0.5` at `s = 1`, rising to `1.0` at `s = 1.5` (`0.5 + 0.5·ln s / ln 1.5`), and `0.5·s` below 1.
`contract.json` sets `scoring.primary` to `steady_state` (the choice of the #1551 search) or `end_to_end`; both speed-ups are always reported.

### The two time metrics disagree on the #1551 candidates

On one A100 80 GB (clean timing groups 1, 2, 5, 6 of the paired runs of PenguinHarness#1551), c6, the candidate the search chose:

| | baseline | c6 | baseline / c6 |
|---|---|---|---|
| steady-state seconds per update | 0.8865 | 0.8742 | **1.014** |
| end-to-end seconds (60 updates) | 92.1 | 114.6 | **0.80** |

c6 sets `torch.compile(..., mode="max-autotune-no-cudagraphs")`: it saves about 1.4 % per update and costs about 22 s of extra
compilation, which 60 updates cannot repay (about 1,800 updates would). With 60 updates, `end_to_end` therefore rewards leaving the
compiler alone and `steady_state` rewards the change. Which one the benchmark ranks by is a design decision for review;
the draft ranks by `steady_state`, matches #1551, and reports the other next to it. `scoring.max_startup_overhead_s` can cap the startup cost.

## Run it

Requirements: Linux x86-64, Docker with Compose v2 and the NVIDIA Container Toolkit, one NVIDIA GPU (the reference numbers are an
A100 80 GB, `sm_80`), network access to Docker Hub, GitHub, PyPI, download.pytorch.org and huggingface.co; [uv](https://docs.astral.sh/uv/) for Harbor.

```bash
# 1. benchmark image, then the task image (downloads and verifies about 1 GB of data; keep the result local, it holds CC BY-NC data)
docker build -t autoresearch-infra:cuda12.8 -f docker/Dockerfile.autoresearch-infra .
docker build -t autoresearch-infra-fixed-steps:local tasks/autoresearch-infra-fixed-steps/environment
# 2. the baseline, as a check of the setup (about 2 minutes; expect val_bpb about 1.645 and about 0.887 s per update on an A100;
#    the unchanged baseline against itself scores a reward of about 0.5)
docker run --rm --gpus device=0 autoresearch-infra-fixed-steps:local ar-eval --repeats 1
# 3. a Harbor trial: see statement/README.md of the package for the full command
```

`ar-eval` is the evaluator in development mode. The verifier is `tests/test.sh`.

## What has been verified, and what has not

Verified without a GPU (in the images, on a CPU-only host): the pinned data and tokenizer reproduce byte for byte against the
13 SHA-256 values of PenguinHarness#1551 (11/11 shards, 2/2 tokenizer files, three independent runs); the image builds with the
locked environment; `ar-prepare-data` verifies and prepares inside the image build; the static checks pass on the baseline, c4 and c6
and reject six of the seven test mutations of `train.py` or `prepare.py`; the seventh, an edit of the schedule formula, is not visible to
static checks and is covered by the `same_schedule` check on the logged learning rate (exercised in the unit tests, not by a real run); the evaluator's 28 unit tests pass on the real probe logs of the baseline, c4 and c6.

**Not yet verified, needs the A100:** the end-to-end run (baseline and candidate through `evaluate.py` on a GPU, `test.sh`, a Harbor
trial); the calibration of the tolerances and of the noise margin on this setup; `gpu-compose.yaml` with a real device; that the
FlashAttention kernel that `train.py` downloads at run time (`kernels-community/flash-attn3` for `sm_80`, no revision pinned upstream)
is stable over time.

## Trust boundary

The evaluator runs the candidate's own `train.py`, which also writes the probe the checks read. It cross-checks the probe against its
own clock (`timing_consistent`) and against the baseline's data checksums, schedule and model digest, but a `train.py` that forges the
probe, the final `val_bpb` or the checksum is not detected by these checks: this draft assumes a cooperative Agent. Making the measurement
independent (the evaluator owning the training loop and the validation, with the candidate supplying only the model and step functions) is
open work.

## Licences

Code of this repository: licence to be set by the maintainer. `karpathy/autoresearch`: MIT. Data: `karpathy/climbmix-400b-shuffle`
(card: `license: mit`, source not stated); the original NVIDIA ClimbMix data is CC BY-NC 4.0, which is how PenguinHarness#1551 treats it:
non-commercial verification only, no data redistributed. The images built here contain the data and must not be published.
