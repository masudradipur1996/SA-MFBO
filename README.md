# SA-MFBO: Structure-Aware Multi-Fidelity Bayesian Optimisation

Code for the paper "Local Beats Global: Exploiting Low-Fidelity Structure in High-Dimensional Multi-Fidelity Bayesian Optimisation" (AAAI-27).

- **Extended version of the paper**, including the technical appendix: [`SA-MFBO_extended.pdf`](SA-MFBO_extended.pdf)
- **Code**: the [`code`](code) folder

This is the code that produced the results reported in the paper.

## Method

SA-MFBO combines three components:

1. a **direction mechanism** that uses an empirical fidelity screen, discrepancy-corrected SPSA estimates, and a fused local GP to recover local optimisation structure;
2. a **value mechanism** that applies target-fidelity LogEI within a TuRBO-style trust region; and
3. an **adaptive portfolio** that selects one feasible mechanism in each round using cost-normalised incumbent improvement.

## Repository structure

The contents of the `code` folder are:

```text
algorithm/             SA-MFBO, baselines, acquisition functions, and GP utilities
benchmark/             Benchmark definitions, fidelity levels, costs, and budgets
hpc_run/               Parallel launchers, Slurm script, resume logic, and monitors
analysis/              Tables, statistical tests, convergence plots, and diagnostics
tests/                 Benchmark and protocol tests
config.py              Seeds, fidelity regime, thread limits, and output paths
run_main.py            Serial entry point for local runs
requirements.txt       Portable dependency list
requirements-lock.txt  Frozen versions of the environment used for the experiments
```

## Installation

Python 3.10 is recommended. All commands below are run from inside the `code` folder.

```bash
cd code
conda create -n sambo python=3.10 -y
conda activate sambo
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Lasso-DNA-180 additionally requires LassoBench:

```bash
pip install git+https://github.com/ksehic/LassoBench.git
```

The first LassoBench run may download the dataset.

Check the installation:

```bash
pytest -q tests/
python run_main.py --quick
```

The quick command runs Random search and SF-LogEI on Forrester with two seeds. It checks the installation only and is not a SA-MFBO reproduction run.

## Run locally

`run_main.py` executes jobs serially and is suitable for a laptop or a small validation run.

```bash
# One SA-MFBO run in the two-level regime
python run_main.py --methods SA-MFBO --benchmarks Forrester1 --seeds 1

# SA-MFBO and MF-MES with two matched seeds
python run_main.py --methods SA-MFBO MF-MES --benchmarks Hartmann6 --seeds 2

# Three-level SA-MFBO run
python run_main.py --regime 3level --methods SA-MFBO --benchmarks Hartmann6 --seeds 2
```

Main options:

```text
--regime       2level or 3level
--methods      one or more registered methods
--benchmarks   one or more registered benchmarks
--seeds        number of consecutive seeds
--seed-base    first seed, default 7100
--budget       optional total-budget override
--status       print the selected grid status without running it
--no-resume    rerun jobs even when they already completed
```

Run `python run_main.py --help` for the complete interface.

Benchmark names: `Forrester1`, `Hartmann6`, `Borehole8`, `XGBoost12`, `XGBoost20`, `Rosenbrock20`, `RastriginSR20`, `RastriginSR50`, `MFB7Region50`, `Rosenbrock100`, `RastriginSR100`, `LassoDNA180`.

Method names: `Random`, `CMA-ES`, `SF-LogEI`, `TuRBO`, `SF-MES`, `MF-MES`, `rMFBO`, `CAGES`, `SA-MFBO`.

## Run on an HPC cluster

Run one fidelity regime at a time:

```bash
REGIME=2level WORKERS=32 bash hpc_run/run_all.sh
REGIME=3level WORKERS=32 bash hpc_run/run_all.sh
```

Set `WORKERS` to the number of CPU cores allocated to the job. Each worker uses one numerical-library thread by default. Do not launch two jobs that write the same regime to the same output directory.

A Slurm array script is provided:

```bash
sbatch hpc_run/slurm_array.sbatch
```

Completed jobs are recorded, so an interrupted campaign continues from where it stopped when the launcher is run again. Progress can be followed with:

```bash
REGIME=2level bash hpc_run/monitor.sh
```

Outputs:

```text
output/results/<regime>/raw/       per-round JSONL logs
output/results/<regime>/status/    completion markers
output/results/<regime>/data/      saved method payloads
output/logs/                       launcher and Slurm logs
```

## Experimental protocol

- ten matched seeds: 7100 to 7109;
- the same Sobol initial design for all methods within each seed;
- two-level regime: lower and target fidelities;
- three-level regime: lower, intermediate, and target fidelities;
- target-equivalent costs: `0.1`, `sqrt(0.1)`, and `1`;
- total budgets, including initialisation:
  - 80 for `d <= 12`;
  - 120 for `15 <= d <= 30`;
  - 150 for `d >= 50`;
- initialisation budget: 25 for `d <= 30` and 20 for `d >= 50`;
- 12 two-level benchmark settings and 11 three-level settings (Borehole has no intermediate fidelity);
- no benchmark-specific SA-MFBO tuning.

The fixed SA-MFBO configuration is:

```text
alpha = 0.1             Q0 = 2.0              Cmin = 0.3
k = 3                   mu_base = 0.1         n_hf = 3
BB clip = [0.2, 5]      direction gate d >= 15
eta = 0.8               gamma = 0.25
tau_succ = 3
tau_fail = max(4, min(floor(d/2), 10))
direction budget share = 25%
```

Implementation notes:

- The 25% direction budget share limits the spending on lower-fidelity SPSA probes.
- The trust region of the value mechanism starts at length 1.0, which covers the full domain, and is reset to 0.4 after a restart.
- The residual quantile of the calibration screen uses an order statistic whose index is capped at the number of available observations, so it is always finite.
- Directional candidates are ranked by the fused GP on a 257-point line along the corrected direction. When a step direction from the previous successful round is available, candidates are ranked on a 25 by 25 grid in the plane spanned by the two directions.

## Generate tables and figures

Analysis scripts read from `output/results/<regime>/` and write to `output/statistics/` and `output/main_figures/`.

```bash
python analysis/statistics/make_tables.py --regime 2level
python analysis/statistics/wilcoxon_holm.py --regime 2level
python analysis/statistics/friedman_nemenyi.py --regime 2level
python analysis/statistics/clocktime_table.py --regime 2level
python analysis/main_figure/sremedian.py --regime 2level
python analysis/main_figure/sremean.py --regime 2level
python analysis/main_figure/box.py --regime 2level
python analysis/main_figure/clocktime.py --regime 2level
python analysis/main_figure/info_tradeoff.py --regime 2level
```

Repeat with `--regime 3level` for the three-level results. Most scripts accept `--methods` to select which methods are included.

## Computational environment

Experiments use CPU execution and `torch.double`. A GPU is not required. Small numerical differences may occur across operating systems, BLAS implementations, and package builds.

## Citation

```bibtex
@inproceedings{ahmad2027samfbo,
  title     = {Local Beats Global: Exploiting Low-Fidelity Structure in High-Dimensional Multi-Fidelity Bayesian Optimisation},
  author    = {Ahmad, Md Masud and Zhang, Yu and Discacciati, Marco and He, Haitao},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Licence

Released under the MIT licence. See `code/LICENSE`.
