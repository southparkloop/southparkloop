#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────
# lisaloop — start_session.sh
# Launch an online poker grinding session
# ─────────────────────────────────────────────────────────────

set -euo pipefail

export LISA_DEVICE="mps"
export LISA_ONLINE__PLATFORM="pokerstars"
export LISA_ONLINE__STAKE="NL50"
export LISA_ONLINE__MAX_TABLES="4"
export LISA_ONLINE__SESSION_DURATION_MINUTES="120"
export LISA_ONLINE__STOP_LOSS_BB="-300"
export LISA_API__TAX_RATE="0.20"

echo "[lisaloop] Starting online session..."
echo "  Platform:  PokerStars"
echo "  Stake:     NL50 (\$0.25/\$0.50)"
echo "  Tables:    4"
echo "  Duration:  120 minutes"
echo "  Stop-loss: -300bb"
echo ""

python3 -m lisaloop.online.session.manager
