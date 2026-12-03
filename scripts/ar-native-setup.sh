#!/usr/bin/env bash
# Native setup (no Docker) of the pinned baseline, environment, data and tokenizer, for GPU hosts without Docker.
# It builds the same things as docker/Dockerfile.autoresearch-infra and the task image:
#   <prefix>/baseline   karpathy/autoresearch at the pinned commit + the baseline patch (both SHA-256 checked)
#   <prefix>/venv       the upstream uv.lock environment (uv sync --frozen)
#   data and tokenizer  in $HOME/.cache/autoresearch (where prepare.py looks), checked against manifests/
# usage: scripts/ar-native-setup.sh <prefix>
# Then, from the repository root (one GPU, nothing else running on it):
#   python3 tasks/autoresearch-infra-fixed-steps-60/tests/evaluate.py --baseline-dir <prefix>/baseline \
#     --python <prefix>/venv/bin/python --candidate <tree>/train.py --workspace <tree> \
#     --workdir <scratch dir> --output-dir <result dir> --gpu <index>
set -euo pipefail
PREFIX=${1:?usage: ar-native-setup.sh <prefix>}
REPO=$(cd "$(dirname "$0")/.." && pwd)
COMMIT=228791fb499afffb54b46200aca536f79142f117
PATCH_SHA=a4abd48951b6ad52f47b89ff05241180a0b501767b0230061b43978b1206b492
PREPARE_SHA=5d083369c28066c2dceb4eabbe71149104043ee89b5618cc005b429c7be6eb64
command -v uv >/dev/null || { echo "uv is required (https://docs.astral.sh/uv/)" >&2; exit 2; }
mkdir -p "$PREFIX"
PREFIX=$(cd "$PREFIX" && pwd)

echo "$PATCH_SHA  $REPO/patches/autoresearch-228791f-to-e96d7be.patch" | sha256sum -c -
if [ ! -f "$PREFIX/baseline/train.py" ]; then
  rm -rf "$PREFIX/src" && git init -q "$PREFIX/src"
  git -C "$PREFIX/src" fetch -q --depth 1 https://github.com/karpathy/autoresearch.git "$COMMIT"
  git -C "$PREFIX/src" checkout -q FETCH_HEAD
  ( cd "$PREFIX/src" && patch -p1 -s < "$REPO/patches/autoresearch-228791f-to-e96d7be.patch" )
  mkdir -p "$PREFIX/baseline"
  ( cd "$PREFIX/src" && cp .python-version train.py prepare.py pyproject.toml uv.lock program.md README.md "$PREFIX/baseline/" )
  rm -rf "$PREFIX/src"
fi
echo "$PREPARE_SHA  $PREFIX/baseline/prepare.py" | sha256sum -c -

( cd "$PREFIX/baseline" && UV_PROJECT_ENVIRONMENT="$PREFIX/venv" uv sync --frozen )
"$PREFIX/venv/bin/python" -c "import sys, torch; print(sys.version.split()[0], 'torch', torch.__version__, 'cuda', torch.version.cuda)"

PATH="$PREFIX/venv/bin:$PATH" AR_MANIFESTS="$REPO/manifests" AR_PREPARE_DIR="$PREFIX/baseline" \
  bash "$REPO/scripts/ar-prepare-data.sh"
echo "ar-native-setup: baseline, environment, data and tokenizer ready under $PREFIX"
