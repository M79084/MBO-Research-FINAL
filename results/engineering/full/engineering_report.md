# Engineering Design Experiment Report

- Mode: full
- Problems: 2
- Algorithms: 6
- Independent runs per algorithm/problem: 30
- Population size: 50
- Function evaluations per run: 10000
- Total runs: 360

## Constraint handling and statistical protocol
- All design problems are minimized with constraints written as g(x) <= 0.
- Search uses a normalized quadratic static penalty (factor 1e8); reported feasibility and engineering objective are evaluated separately.
- Pressure-vessel shell/head thicknesses are projected upward to multiples of 1/16 inch.
- Friedman and paired Wilcoxon tests use penalized fitness across matched seeds; Holm correction covers the 15 pairwise tests per problem.
- Feasible-objective summaries include feasible runs only; feasibility rate is always reported alongside them.

## Welded Beam

- Friedman statistic: 117.44761904761913
- Friedman p-value: 1.0894417849751803e-23
- Matched seeds used in statistical tests: 30

| Algorithm | Feasible runs | Feasibility rate | Mean feasible objective | Std | Best feasible objective | Mean runtime (s) |
|---|---:|---:|---:|---:|---:|---:|
| Continuous MBO | 30/30 | 100.0% | 2.4377681 | 0.63232 | 1.780621 | 0.1735 |
| Hybrid MBO-PSO | 30/30 | 100.0% | 1.8420247 | 0.10026 | 1.7519663 | 0.5454 |
| AH-MBO | 30/30 | 100.0% | 1.8563823 | 0.12986 | 1.7522029 | 0.2437 |
| PSO | 27/30 | 90.0% | 1.7571631 | 0.017114 | 1.7509538 | 0.2340 |
| GWO | 29/30 | 96.7% | 1.7587542 | 0.0071293 | 1.7536054 | 0.3333 |
| WOA | 0/30 | 0.0% |  |  |  | 0.2039 |

### Pairwise Wilcoxon tests with Holm correction

| Algorithm A | Algorithm B | A better seeds | B better seeds | Holm-adjusted p | Significant |
|---|---|---:|---:|---:|---|
| Continuous MBO | Hybrid MBO-PSO | 2 | 28 | 7.20844e-07 | Yes |
| Continuous MBO | AH-MBO | 2 | 28 | 8.19564e-07 | Yes |
| Continuous MBO | PSO | 1 | 29 | 5.58794e-08 | Yes |
| Continuous MBO | GWO | 0 | 30 | 2.79397e-08 | Yes |
| Continuous MBO | WOA | 28 | 2 | 1.78628e-06 | Yes |
| Hybrid MBO-PSO | AH-MBO | 18 | 12 | 0.515848 | No |
| Hybrid MBO-PSO | PSO | 4 | 26 | 6.98306e-05 | Yes |
| Hybrid MBO-PSO | GWO | 6 | 24 | 3.5841e-05 | Yes |
| Hybrid MBO-PSO | WOA | 30 | 0 | 2.79397e-08 | Yes |
| AH-MBO | PSO | 3 | 27 | 0.000156164 | Yes |
| AH-MBO | GWO | 9 | 21 | 0.000156164 | Yes |
| AH-MBO | WOA | 30 | 0 | 2.79397e-08 | Yes |
| PSO | GWO | 25 | 5 | 0.0416997 | Yes |
| PSO | WOA | 30 | 0 | 2.79397e-08 | Yes |
| GWO | WOA | 30 | 0 | 2.79397e-08 | Yes |

## Pressure Vessel

- Friedman statistic: 106.45714285714291
- Friedman p-value: 2.2955472789370277e-21
- Matched seeds used in statistical tests: 30

| Algorithm | Feasible runs | Feasibility rate | Mean feasible objective | Std | Best feasible objective | Mean runtime (s) |
|---|---:|---:|---:|---:|---:|---:|
| Continuous MBO | 29/30 | 96.7% | 12618.107 | 5460.1 | 6471.3771 | 0.1908 |
| Hybrid MBO-PSO | 21/30 | 70.0% | 6619.9067 | 441.29 | 6059.964 | 0.2573 |
| AH-MBO | 14/30 | 46.7% | 6312.4492 | 242.5 | 6060.7234 | 0.2589 |
| PSO | 0/30 | 0.0% |  |  |  | 0.2502 |
| GWO | 24/30 | 80.0% | 6243.5491 | 397.2 | 6061.2922 | 0.3510 |
| WOA | 5/30 | 16.7% | 11015.021 | 5963.7 | 7658.1804 | 0.2196 |

### Pairwise Wilcoxon tests with Holm correction

| Algorithm A | Algorithm B | A better seeds | B better seeds | Holm-adjusted p | Significant |
|---|---|---:|---:|---:|---|
| Continuous MBO | Hybrid MBO-PSO | 2 | 28 | 2.08616e-07 | Yes |
| Continuous MBO | AH-MBO | 1 | 29 | 9.31323e-08 | Yes |
| Continuous MBO | PSO | 1 | 29 | 1.17347e-07 | Yes |
| Continuous MBO | GWO | 0 | 30 | 2.79397e-08 | Yes |
| Continuous MBO | WOA | 22 | 8 | 0.0635896 | No |
| Hybrid MBO-PSO | AH-MBO | 8 | 22 | 0.0833994 | No |
| Hybrid MBO-PSO | PSO | 9 | 21 | 0.14913 | No |
| Hybrid MBO-PSO | GWO | 7 | 23 | 0.0243261 | Yes |
| Hybrid MBO-PSO | WOA | 29 | 1 | 4.09782e-08 | Yes |
| AH-MBO | PSO | 8 | 22 | 0.19093 | No |
| AH-MBO | GWO | 7 | 23 | 0.0683162 | No |
| AH-MBO | WOA | 30 | 0 | 2.79397e-08 | Yes |
| PSO | GWO | 11 | 19 | 0.153442 | No |
| PSO | WOA | 30 | 0 | 2.79397e-08 | Yes |
| GWO | WOA | 30 | 0 | 2.79397e-08 | Yes |

