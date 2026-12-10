#!/usr/bin/env bash
# DIMENSION-GATE STUDY only (2-level): ungated-full vs value-only across
# d in {2..100} plus ungated runs on Panel A.
set -e
cd "$(dirname "$0")/.."
mkdir -p output/logs
PY="${PYTHON:-python}"
echo "[launcher] sweep workers=${WORKERS:-8} interpreter=$(command -v "$PY")"
PYTHONWARNINGS=ignore SAMBO_FIDELITY_REGIME=2level CAMPAIGN_MODE=sweep \
  "$PY" hpc_run/campaign.py 2>&1 | tee -a output/logs/dimension_sweep.log
