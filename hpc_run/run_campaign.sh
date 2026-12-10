#!/usr/bin/env bash
# FULL CAMPAIGN, one regime per invocation, ONE saturated longest-first
# queue (main + ablations + screening + 2-level dimension sweep).
#   REGIME=2level WORKERS=120 bash hpc_run/run_campaign.sh
# Env knobs: WORKERS, BENCHMARKS / METHODS / EXCLUDE, PYTHON (interpreter
# override; default `python`, which must be the project conda env -- the
# launcher prints the resolved interpreter so a wrong one is visible
# immediately). Resumable; never launch the same REGIME twice concurrently.
set -e
cd "$(dirname "$0")/.."
mkdir -p output/logs
REGIME="${REGIME:-2level}"
PY="${PYTHON:-python}"
echo "[launcher] regime=$REGIME workers=${WORKERS:-8} interpreter=$(command -v "$PY")"
PYTHONWARNINGS=ignore SAMBO_FIDELITY_REGIME="$REGIME" CAMPAIGN_MODE=campaign \
  "$PY" hpc_run/campaign.py 2>&1 | tee -a "output/logs/campaign_${REGIME}.log"
