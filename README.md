# MBO-Research: Adaptive Hybrid Migrating Birds Optimization

Research code and experimental data for a comparative study of continuous and constrained optimization using MBO-derived methods.

## Scope and scientific positioning

The original Migrating Birds Optimization (MBO) algorithm was introduced for permutation-based combinatorial optimization, particularly the Quadratic Assignment Problem (QAP). This repository keeps that distinction explicit:

- `src/qap_mbo.py` implements a permutation/QAP-oriented MBO variant.
- `src/continuous_mbo.py` is a continuous adaptation using bounded stochastic perturbations.
- `src/mbo.py` implements the project's Hybrid MBO-PSO method.
- `src/ah_mbo.py` implements the proposed Adaptive Hybrid MBO (AH-MBO).
- `src/pso.py`, `src/gwo.py`, and `src/woa.py` implement comparison algorithms.

The continuous methods are adaptations developed for this study; their benchmark results are **not** a direct reproduction of the original paper's QAP experiments.

The benchmark collection contains 23 selected classical continuous test functions. It is not an official CEC benchmark suite.

## Main experimental design

### Continuous benchmarks
- 23 selected functions
- 6 algorithms
- 30 independent seeds (0–29)
- Dimension: 30
- Population: 50
- Function-evaluation budget: 10,000 per run
- Total: 4,140 runs

### Constrained engineering design
- Welded-beam design
- Pressure-vessel design
- 6 algorithms
- 30 independent seeds (0–29)
- Population: 50
- Function-evaluation budget: 10,000 per run
- Total: 360 runs

The engineering experiments report feasibility rates separately from objective statistics over feasible runs. Statistical comparisons use penalized fitness so infeasible runs are not silently discarded. See the experiment reports and configuration files under `results/`.

## Algorithms compared

1. Continuous MBO
2. Hybrid MBO-PSO
3. AH-MBO
4. Particle Swarm Optimization (PSO)
5. Grey Wolf Optimizer (GWO)
6. Whale Optimization Algorithm (WOA)

`src/alo_mbo.py` contains a separate ALO-MBO design, but it was not part of the final six-algorithm benchmark and engineering comparison. Do not attribute experimental results to ALO-MBO.

## Repository structure

```text
docs/                  Algorithm notes, problem definitions, comparisons
src/                   Optimizers, benchmark functions, experiment runners
tests/                 Automated tests
results/
  full_experiments/    Raw benchmark runs, summaries, convergence data
  engineering/         Raw engineering runs, summaries, statistics, plots
  statistical_analysis/ Statistical summaries and rank analysis
  plots/               Additional result figures
  tables/              Derived result tables
MBO_References_Final.bib
requirements.txt
```

## Installation

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
```

Windows PowerShell:
```powershell
.venv\Scripts\Activate.ps1
```

macOS/Linux:
```bash
source .venv/bin/activate
```

Install dependencies:
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run tests

From the repository root:

```bash
python -m pytest -q
```

The archived project was checked with the full test suite: **32 tests passed**.

## Reproduce the experiments

Run a small technical pilot first:

```bash
python -m src.run_full_experiments --mode pilot
python -m src.run_engineering_experiments --mode pilot
```

Run the complete continuous benchmark experiment:

```bash
python -m src.run_full_experiments --mode full
```

Run the complete engineering experiment:

```bash
python -m src.run_engineering_experiments --mode full
```

The full runs are computationally intensive. They regenerate result files under `results/`; the archived CSV files are the results used in the accompanying analysis. Do not mix pilot and full-run records.

## Results and data

- `results/full_experiments/full/raw_runs.csv`: run-level benchmark outcomes.
- `results/full_experiments/full/summary.csv`: per-function summaries.
- `results/full_experiments/full/convergence.csv`: best-so-far history by function evaluation.
- `results/engineering/full/raw_runs.csv`: run-level engineering outcomes, including feasibility and constraint information.
- `results/engineering/full/summary.csv`: feasibility and feasible-objective summaries.
- `results/engineering/full/wilcoxon_holm_pairwise.csv`: paired post-hoc comparisons.
- `results/engineering/full/experiment_config.json`: engineering experiment configuration.
- `results/statistical_analysis/`: benchmark ranks and statistical summaries.

See `DATA_README.md` for a compact data dictionary and interpretation notes.

## Main findings (summary)

On the selected benchmark suite, WOA and GWO obtained the best average ranks. AH-MBO significantly outperformed the two MBO-derived baselines included in the study, but it was not statistically superior to all comparison algorithms.

On welded-beam design, AH-MBO was feasible in all 30 runs, while PSO and GWO achieved lower mean feasible costs. On pressure-vessel design, GWO achieved the highest feasibility rate and lowest mean feasible objective among the compared methods. The findings therefore indicate problem-dependent performance rather than universal superiority of AH-MBO.

## Manuscript

The current manuscript working files are in `manuscript/`. They are supplied for transparency and are not a substitute for the journal's final acceptance-stage formatting. Author details, funding/conflict declarations, data repository URL, and any remaining submission metadata must be completed before journal submission.

## Reference

Duman, E., Uysal, M., & Alkaya, A. F. (2012). Migrating birds optimization: A new metaheuristic approach and its performance on the quadratic assignment problem. *Information Sciences, 217*, 65–77. https://doi.org/10.1016/j.ins.2012.06.032

The full bibliography used during manuscript preparation is provided in `MBO_References_Final.bib`.

## Data and code availability

The repository contains the source code, archived run-level data, experiment summaries, and plotting outputs needed to inspect the reported experiments. For a journal submission, create a public GitHub repository and cite its permanent release/commit URL in the manuscript. A DOI-backed archive (for example, Zenodo linked to the GitHub release) is recommended if a citable, long-term data record is required.

## License

No open-source license has been assigned yet. Until a license is added, standard copyright applies; public visibility on GitHub does not by itself grant permission to reuse or redistribute the code.
