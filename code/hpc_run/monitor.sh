#!/bin/bash
# ============================================================================
# monitor.sh -- live progress monitor.
#
# Usage:
#   bash hpc_run/monitor.sh                              # default suite, watch
#   bash hpc_run/monitor.sh --benchmarks Hartmann Branin  # custom suite
#   bash hpc_run/monitor.sh --once                        # single snapshot, no watch
#
# Reads ONLY the atomic status markers in output/results/${REGIME:-2level}/status/ -- always accurate,
# regardless of whether jobs are running under nohup, in another terminal,
# or on a completely different machine writing to a shared results dir.
# ============================================================================
set -e
cd "$(dirname "$0")/.."   # repo root

REGIME="${REGIME:-2level}"
BENCHMARKS="$(REGIME=$REGIME python3 -c "import sys,os; sys.path.insert(0,'.'); \
from benchmark.registry import suite; print(' '.join(suite(os.environ['REGIME'])))")"
METHODS="Random CMA-ES SF-LogEI TuRBO SF-MES MF-MES rMFBO SA-MFBO MF-GP-UCB CAGES"
SEEDS=10
SEED_BASE=7100
INTERVAL=10
WATCH="--watch"

# allow overriding any of the above via CLI args (passed straight through)
EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --once) WATCH=""; shift ;;
    --interval) INTERVAL="$2"; shift 2 ;;
    --benchmarks) shift; BENCHMARKS=""; while [[ $# -gt 0 && "$1" != --* ]]; do BENCHMARKS="$BENCHMARKS $1"; shift; done ;;
    --methods) shift; METHODS=""; while [[ $# -gt 0 && "$1" != --* ]]; do METHODS="$METHODS $1"; shift; done ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done

SAMBO_FIDELITY_REGIME="$REGIME" python3 hpc_run/live_monitor.py \
    --methods $METHODS \
    --benchmarks $BENCHMARKS \
    --seeds "$SEEDS" --seed-base "$SEED_BASE" \
    --interval "$INTERVAL" $WATCH "${EXTRA_ARGS[@]}"
