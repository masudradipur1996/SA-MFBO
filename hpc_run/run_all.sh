#!/usr/bin/env bash
# MAIN EXPERIMENT only (9 methods x suite; use run_campaign.sh for the
# all-in-one queue). REGIME=2level|3level; env knobs as run_campaign.sh.
set -e
cd "$(dirname "$0")/.."
mkdir -p output/logs
REGIME="${REGIME:-2level}"
PY="${PYTHON:-python}"
echo "[launcher] regime=$REGIME workers=${WORKERS:-8} interpreter=$(command -v "$PY")"
PYTHONWARNINGS=ignore SAMBO_FIDELITY_REGIME="$REGIME" CAMPAIGN_MODE=main \
  "$PY" hpc_run/campaign.py 2>&1 | tee -a "output/logs/main_${REGIME}.log"
