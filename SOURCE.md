# Provenance

| item | source | pinned to |
|---|---|---|
| training code | https://github.com/karpathy/autoresearch (MIT) | `228791fb499afffb54b46200aca536f79142f117` |
| baseline patch `patches/autoresearch-228791f-to-e96d7be.patch` | PenguinHarness [PR #1551](https://github.com/Prism-Shadow/penguin-harness/pull/1551) | SHA-256 `a4abd48951b6ad52f47b89ff05241180a0b501767b0230061b43978b1206b492` |
| patch contents | step-based update count (`AR_STEPS`), SDPA fallback for GPUs without a FlashAttention-3 build, a loader race fix (two pinned staging buffers with event synchronisation, in `prepare.py`), an opt-in per-update probe (`INFRARSI_PROBE`, `INFRARSI_PROBE_DATA`), `DEVICE_BATCH_SIZE` 128 | `prepare.py` after the patch: SHA-256 `5d083369c28066c2dceb4eabbe71149104043ee89b5618cc005b429c7be6eb64` |
| data | https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle (card: `license: mit`; original NVIDIA ClimbMix: CC BY-NC 4.0) | revision `915333b4f8b8684f39aeaafea600fea6f43fb703` (2026-03-03); `manifests/data-sha256.txt` |
| tokenizer | trained locally by the frozen `prepare.py` | `manifests/tokenizer-sha256.txt` (retrained and reproduced byte for byte in three runs on a second, CPU-only machine) |
| attention kernels | https://huggingface.co/kernels-community/flash-attn3 (non-Hopper GPUs), https://huggingface.co/varunneal/flash-attention-3 (Hopper); `train.py` loads them with `kernels.get_kernel` without a revision, `ar-prepare-data.sh` pins them | `e29f138fc363b396e5d2706c8a5f6fa7d36f41e0`, `de87b9b5af06dd9984df595bef90b2eba44b181a` |
| Python | upstream `.python-version` | 3.10 (3.10.20 in the calibration) |
| GPU image convention | https://github.com/Prism-Shadow/kernelbench `docker/Dockerfile.kernelbench-cuda`, `docker/gpu-compose.yaml` | `fb64c8303b77cde365dd7a3adb7c8ec132ec4375` |
| base image | `nvidia/cuda:12.8.1-devel-ubuntu22.04` | digest `sha256:a99a1860ba8e2916e5c3e73b72ec4c4301653a84586e05bfc9a2aa2d58027e97` |
| uv | https://github.com/astral-sh/uv | 0.13.12, SHA-256 `0bc2e0afabc7791518b20545e54bc5dec8c401b4063ce4b5060133a73210f8ee` |
| Harbor | https://github.com/harbor-framework/harbor | `harbor==0.23.0` |
| test fixtures `tasks/autoresearch-infra-fixed-steps-60/tests/fixtures/` | runs of the A100 calibration in README.md: harness and score records, probe lines and the train.py summary of each run; local paths replaced by `<prefix>` | 2026-12-03 |
