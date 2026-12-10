#!/usr/bin/env bash
# ABLATION STUDY only: SA-MFBO + its four variants on suite + screening.
# Runs both regimes unless REGIME is set.
set -e
cd "$(dirname "$0")/.."
mkdir -p output/logs
PY="${PYTHON:-python}"
for REG in ${REGIME:-2level 3level}; do
  echo "[launcher] regime=$REG workers=${WORKERS:-8} interpreter=$(command -v "$PY")"
  PYTHONWARNINGS=ignore SAMBO_FIDELITY_REGIME="$REG" CAMPAIGN_MODE=ablation \
    "$PY" hpc_run/campaign.py 2>&1 | tee -a "output/logs/ablation_${REG}.log"
done
