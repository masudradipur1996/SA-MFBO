#!/usr/bin/env bash
#SBATCH --job-name=samfbo
#SBATCH --output=output/logs/slurm_%A_%a.out
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --array=0-1
# Array element 0 runs the 2-level study, element 1 the 3-level study.
# Submit from the repo root:  sbatch hpc_run/slurm_array.sbatch
# Adjust --cpus-per-task/WORKERS to the node; runs are resumable, so a
# timed-out array element can simply be resubmitted.
cd "$SLURM_SUBMIT_DIR"
source ~/.bashrc
conda activate sambo
REGIMES=(2level 3level)
export SAMBO_THREADS_PER_WORKER=1
REGIME="${REGIMES[$SLURM_ARRAY_TASK_ID]}" WORKERS="$SLURM_CPUS_PER_TASK" bash hpc_run/run_campaign.sh
