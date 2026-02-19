#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────
# lisaloop — start_training.sh
# Launch the full training pipeline on Mac Mini M4
# ─────────────────────────────────────────────────────────────

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m'

echo -e "${YELLOW}"
echo "  ██╗     ██╗███████╗ █████╗ ██╗      ██████╗  ██████╗ ██████╗"
echo "  ██║     ██║██╔════╝██╔══██╗██║     ██╔═══██╗██╔═══██╗██╔══██╗"
echo "  ██║     ██║███████╗███████║██║     ██║   ██║██║   ██║██████╔╝"
echo "  ██║     ██║╚════██║██╔══██║██║     ██║   ██║██║   ██║██╔═══╝"
echo "  ███████╗██║███████║██║  ██║███████╗╚██████╔╝╚██████╔╝██║"
echo "  ╚══════╝╚═╝╚══════╝╚═╝  ╚═╝╚══════╝ ╚═════╝  ╚═════╝ ╚═╝"
echo -e "${NC}"
echo -e "${CYAN}v0.8.47 — survive or die${NC}"
echo ""

# ── Environment ──
export LISA_DEVICE="mps"
export LISA_SEED="42"
export LISA_DETERMINISTIC="true"
export LISA_MON__LOG_LEVEL="INFO"
export LISA_MON__PROMETHEUS_PORT="9090"
export LISA_MON__DASHBOARD_PORT="8080"
export LISA_API__INITIAL_BALANCE="190.41"
export LISA_API__TAX_RATE="0.20"
export LISA_TRAIN__BATCH_SIZE="2048"
export LISA_TRAIN__LEARNING_RATE="0.0002"
export LISA_TRAIN__MIXED_PRECISION="true"
export LISA_SP__HANDS_PER_CYCLE="10000"
export LISA_SP__NUM_PARALLEL_GAMES="64"
export LISA_MCCFR__ITERATIONS_PER_CYCLE="10000"
export LISA_MCCFR__USE_DEEP_CFR="true"

# ── Pre-flight checks ──
echo -e "${CYAN}[PRE-FLIGHT]${NC} Checking environment..."

# Check Python version
PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}')
echo -e "  Python: ${GREEN}${PYTHON_VERSION}${NC}"

# Check device
if python3 -c "import torch; assert torch.backends.mps.is_available()" 2>/dev/null; then
    echo -e "  Device: ${GREEN}Apple MPS (M4 Neural Engine)${NC}"
elif python3 -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    echo -e "  Device: ${GREEN}CUDA GPU${NC}"
else
    echo -e "  Device: ${YELLOW}CPU (fallback)${NC}"
    export LISA_DEVICE="cpu"
fi

# Check memory
if [[ "$(uname)" == "Darwin" ]]; then
    MEMORY_GB=$(sysctl -n hw.memsize 2>/dev/null | awk '{printf "%.0f", $1/1024/1024/1024}')
    echo -e "  Memory: ${GREEN}${MEMORY_GB}GB Unified${NC}"
fi

# Check disk space
DISK_FREE=$(df -h "$PROJECT_DIR" | tail -1 | awk '{print $4}')
echo -e "  Disk:   ${GREEN}${DISK_FREE} available${NC}"

echo ""

# ── Create directories ──
mkdir -p "$PROJECT_DIR/data/checkpoints"
mkdir -p "$PROJECT_DIR/data/replay_buffer"
mkdir -p "$PROJECT_DIR/data/arena_results"
mkdir -p "$PROJECT_DIR/logs"

# ── Check for existing checkpoint ──
RESUME_FLAG=""
LATEST_CHECKPOINT=$(find "$PROJECT_DIR/data/checkpoints" -name "*.pt" -type f 2>/dev/null | sort -r | head -1)
if [[ -n "$LATEST_CHECKPOINT" ]]; then
    echo -e "${YELLOW}[CHECKPOINT]${NC} Found: $(basename "$LATEST_CHECKPOINT")"
    read -p "  Resume from this checkpoint? [Y/n] " -n 1 -r
    echo ""
    if [[ $REPLY =~ ^[Yy]$ ]] || [[ -z $REPLY ]]; then
        RESUME_FLAG="--resume"
        echo -e "  ${GREEN}Resuming from checkpoint.${NC}"
    fi
fi

echo ""
echo -e "${GREEN}[START]${NC} Launching training pipeline..."
echo -e "  Hands/cycle:  ${CYAN}10,000${NC}"
echo -e "  MCCFR iters:  ${CYAN}10,000${NC}"
echo -e "  Batch size:   ${CYAN}2,048${NC}"
echo -e "  API Credits:  ${YELLOW}\$190.41${NC}"
echo -e "  Tax rate:     ${RED}20%${NC}"
echo ""

# ── Launch monitoring in background ──
echo -e "${CYAN}[MONITOR]${NC} Starting Prometheus metrics on :${LISA_MON__PROMETHEUS_PORT}..."
python3 -m lisaloop.monitoring.telemetry.collector &
MONITOR_PID=$!

echo -e "${CYAN}[DASHBOARD]${NC} Starting dashboard on http://localhost:${LISA_MON__DASHBOARD_PORT}..."
python3 -m lisaloop.monitoring.dashboard.server &
DASHBOARD_PID=$!

# ── Trap for cleanup ──
cleanup() {
    echo ""
    echo -e "${RED}[SHUTDOWN]${NC} Graceful shutdown initiated..."
    kill $MONITOR_PID 2>/dev/null || true
    kill $DASHBOARD_PID 2>/dev/null || true
    echo -e "${GREEN}[DONE]${NC} lisaloop stopped. Credits preserved."
    exit 0
}
trap cleanup SIGINT SIGTERM

# ── Main training loop ──
echo ""
echo -e "${GREEN}════════════════════════════════════════════════════════${NC}"
echo -e "${GREEN}  lisaloop training pipeline — survive or die${NC}"
echo -e "${GREEN}════════════════════════════════════════════════════════${NC}"
echo ""

cd "$PROJECT_DIR"
python3 -m lisaloop.training.orchestrator $RESUME_FLAG

# ── Cleanup ──
cleanup
