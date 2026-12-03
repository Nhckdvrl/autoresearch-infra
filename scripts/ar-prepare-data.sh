#!/usr/bin/env bash
# Download the pinned data, verify it, train the tokenizer and verify that too. Idempotent.
#   data:      the 11 shards at the Hugging Face revision in contract.json, checked against manifests/data-sha256.txt
#   tokenizer: trained by the frozen prepare.py on CPU (about 35 s); both files checked against manifests/tokenizer-sha256.txt
# prepare.py itself is not modified: the shards are placed first, so its downloader finds them and skips.
# Files go to $HOME/.cache/autoresearch (the location prepare.py hardcodes); set HOME to relocate them.
# Environment: AR_MANIFESTS (default /opt/ar-eval/manifests), AR_PREPARE_DIR (default /opt/baseline).
set -euo pipefail
REV=915333b4f8b8684f39aeaafea600fea6f43fb703
BASE=https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle/resolve/$REV
CACHE=$HOME/.cache/autoresearch
MAN=${AR_MANIFESTS:-/opt/ar-eval/manifests}
PREP_DIR=${AR_PREPARE_DIR:-/opt/baseline}
mkdir -p "$CACHE/data"
while read -r sha path; do
  f="$CACHE/$path"
  if [ -f "$f" ] && [ "$(sha256sum "$f" | cut -d' ' -f1)" = "$sha" ]; then continue; fi
  echo "download $(basename "$path")"
  curl -fsSL --retry 5 --retry-delay 3 -o "$f.tmp" "$BASE/$(basename "$path")"
  mv "$f.tmp" "$f"
done < "$MAN/data-sha256.txt"
( cd "$CACHE" && sha256sum -c "$MAN/data-sha256.txt" )
if ! ( cd "$CACHE" && sha256sum -c --quiet "$MAN/tokenizer-sha256.txt" ) >/dev/null 2>&1; then
  rm -rf "$CACHE/tokenizer"
  ( cd "$PREP_DIR" && python prepare.py --num-shards 10 )
fi
( cd "$CACHE" && sha256sum -c "$MAN/tokenizer-sha256.txt" )
echo "ar-prepare-data: data and tokenizer match the manifests"
