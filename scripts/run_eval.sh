#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────
# lisaloop — run_eval.sh
# Evaluate current model against all baselines
# ─────────────────────────────────────────────────────────────

set -euo pipefail

export LISA_DEVICE="mps"

echo "[lisaloop] Running evaluation suite..."
echo "  Hands per match: 10,000"
echo "  Opponents: random, calling_station, TAG, LAG, GTO_approx"
echo ""

python3 -m lisaloop.evaluation.run_eval \
    --hands 10000 \
    --opponent all \
    --output data/arena_results/eval_$(date +%Y%m%d_%H%M%S).json

echo ""
echo "[lisaloop] Evaluation complete."
