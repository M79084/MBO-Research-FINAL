# Experimental data guide

## Benchmark experiment

`results/full_experiments/full/raw_runs.csv` contains one row per independent run. Expected dimensions:
- 23 functions × 6 algorithms × 30 seeds = 4,140 rows.
- `dimension` = 30; `population_size` = 50; `evaluations` = 10,000.

`summary.csv` aggregates outcomes per function and algorithm. `convergence.csv` stores best-so-far values indexed by actual function evaluations. The benchmark set is a selected collection of classical functions, not an official CEC suite.

## Engineering experiments

`results/engineering/full/raw_runs.csv` contains:
- 2 problems × 6 algorithms × 30 seeds = 360 rows.
- Per-run objective, penalized fitness, feasibility flag, maximum normalized constraint violation, design variables, and constraint values.

`summary.csv` reports feasibility counts/rates and objective statistics over feasible runs only. Algorithms with zero feasible runs have blank feasible-objective summaries; this is not zero cost.

The engineering statistical comparisons use penalized fitness across matched seeds, retaining infeasible runs in the statistical comparison. Feasible-objective descriptive statistics are a separate summary.

## Pilot data

Any folder named `pilot` contains technical smoke-test runs with reduced settings. Pilot results must not be pooled with the full experimental results.

## Reproducibility

The experiment runner scripts and dependencies are included in the repository. Re-running full experiments overwrites or regenerates files under the relevant result directories; preserve a copy of the archived results before rerunning if you need an immutable record.
