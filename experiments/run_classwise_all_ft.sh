#!/usr/bin/env bash
# Post-hoc test-set metrics (acc, per-class recall / UAR, confusion matrix) for all *fine-tune* runs.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COMP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python3}"
OUT="${COMP}/results/classwise_metrics_all_ft.json"
mkdir -p "$(dirname "${OUT}")"
"${PY}" "${COMP}/compute_classwise_metrics.py" \
  --paper-runs "${COMP}/paper_runs" \
  --data-root "${REPO_ROOT}/data/LeafNetBinary5" \
  --checkpoint-policy best_from_log \
  --output-json "${OUT}"
echo "Wrote ${OUT}"
