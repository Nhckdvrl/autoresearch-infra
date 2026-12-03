#!/usr/bin/env bash
# Harbor verifier entrypoint: score /workspace/train.py against the pristine baseline on this GPU.
set -uo pipefail
mkdir -p /logs/verifier

python3 -I /tests/evaluate.py \
  --contract /tests/contract.json \
  --candidate /workspace/train.py \
  --workspace /workspace \
  --baseline-dir /opt/baseline \
  --workdir /tmp/ar-verify \
  --output-dir /logs/verifier || {
    rc=$?
    if [ ! -f /logs/verifier/reward.txt ]; then
      echo "0.0" > /logs/verifier/reward.txt
      echo '{"reward": 0.0}' > /logs/verifier/reward.json
      printf '{"valid": false, "reward": 0.0, "error": "evaluator terminated abnormally (exit_code=%d)"}\n' "$rc" > /logs/verifier/autoresearch_metrics.json
    fi
    exit 0
  }
