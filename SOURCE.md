# Provenance

| item | source | pinned to |
|---|---|---|
| training code | https://github.com/karpathy/autoresearch (MIT) | `228791fb499afffb54b46200aca536f79142f117` |
| baseline patch `patches/autoresearch-228791f-to-e96d7be.patch` | gist https://gist.github.com/Nhckdvrl/18b16626da74de0a8acc01fa753dc3b1, file `autoresearch-228791f-to-e96d7be.patch`, from PenguinHarness [PR #1551](https://github.com/Prism-Shadow/penguin-harness/pull/1551#issuecomment-6997394473) | gist revision `067c2c5b52845dac490b7e980c6f122f1215a57a`; file SHA-256 `a4abd48951b6ad52f47b89ff05241180a0b501767b0230061b43978b1206b492` |
| patch contents | step-based update count (`AR_STEPS`), SDPA fallback for GPUs without a FlashAttention-3 build, a loader race fix (two pinned staging buffers with event synchronisation, in `prepare.py`), an opt-in per-update probe (`INFRARSI_PROBE`, `INFRARSI_PROBE_DATA`), `DEVICE_BATCH_SIZE` 128 | `prepare.py` after the patch: SHA-256 `5d083369c28066c2dceb4eabbe71149104043ee89b5618cc005b429c7be6eb64` |
| data | https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle (card: `license: mit`; original NVIDIA ClimbMix: CC BY-NC 4.0) | revision `915333b4f8b8684f39aeaafea600fea6f43fb703` (2026-03-03); `manifests/data-sha256.txt` |
| tokenizer | trained locally by the frozen `prepare.py` | `manifests/tokenizer-sha256.txt` (reproduced byte for byte in three runs on a second machine, see README) |
| expected hashes | PenguinHarness#1551, second reply | the 13 values in `manifests/` |
| GPU image convention | https://github.com/Prism-Shadow/kernelbench `docker/Dockerfile.kernelbench-cuda`, `docker/gpu-compose.yaml` | `fb64c8303b77cde365dd7a3adb7c8ec132ec4375` |
| base image | `nvidia/cuda:12.8.1-devel-ubuntu22.04` | digest `sha256:a99a1860ba8e2916e5c3e73b72ec4c4301653a84586e05bfc9a2aa2d58027e97` |
| uv | https://github.com/astral-sh/uv | 0.13.12, SHA-256 `0bc2e0afabc7791518b20545e54bc5dec8c401b4063ce4b5060133a73210f8ee` |
| Harbor | https://github.com/harbor-framework/harbor | `harbor==0.23.0` |
| test fixtures `tasks/*/tests/fixtures/` | the paired-run probe logs and train.py summaries of the same gist (`paired-probe.jsonl`, `paired-train-summaries.txt`), re-split by `tests/make_fixtures.py` | gist revision above; `meta.json` timestamps are synthetic |
