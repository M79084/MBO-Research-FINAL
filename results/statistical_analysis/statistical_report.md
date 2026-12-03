# Statistical Analysis of Full MBO Benchmark Experiments

## Experimental data
- Functions: 23
- Algorithms: 6
- Independent runs per function/algorithm: 30
- Total runs: 4140
- Dimension: 30
- Population size: 50
- Function evaluations per run: 10000

## Friedman test
- Statistic: 69.40298507
- p-value: 1.364122122e-13
- Significant at alpha=0.05: Yes

## Average ranks (lower is better)
| Algorithm | Average rank | Functions won |
|---|---:|---:|
| WOA | 1.9348 | 16 |
| GWO | 1.9783 | 7 |
| AH-MBO | 3.4348 | 0 |
| PSO | 3.4783 | 0 |
| Hybrid MBO-PSO | 4.4783 | 0 |
| Continuous MBO | 5.6957 | 0 |

## Pairwise Wilcoxon tests with Holm correction
The paired observations are the 23 function-level mean fitness values. Lower fitness is better. The Holm correction is applied across all 15 pairs.

| Algorithm A | Algorithm B | A better | B better | p-value | Holm p | Significant |
|---|---|---:|---:|---:|---:|---|
| AH-MBO | Continuous MBO | 21 | 2 | 3.26633e-05 | 0.000424623 | Yes |
| AH-MBO | GWO | 2 | 21 | 0.00111842 | 0.00894737 | Yes |
| AH-MBO | Hybrid MBO-PSO | 20 | 3 | 0.00188494 | 0.0131946 | Yes |
| AH-MBO | PSO | 11 | 12 | 0.822927 | 0.930197 | No |
| AH-MBO | WOA | 5 | 18 | 0.118646 | 0.474585 | No |
| Continuous MBO | GWO | 1 | 22 | 3.26633e-05 | 0.000424623 | Yes |
| Continuous MBO | Hybrid MBO-PSO | 2 | 21 | 3.26633e-05 | 0.000424623 | Yes |
| Continuous MBO | PSO | 0 | 23 | 2.38419e-07 | 3.57628e-06 | Yes |
| Continuous MBO | WOA | 2 | 21 | 2.09808e-05 | 0.000293732 | Yes |
| GWO | Hybrid MBO-PSO | 22 | 1 | 0.000106573 | 0.00106573 | Yes |
| GWO | PSO | 21 | 2 | 0.000638723 | 0.00574851 | Yes |
| GWO | WOA | 6 | 16 | 0.465099 | 0.930197 | No |
| Hybrid MBO-PSO | PSO | 7 | 16 | 0.126213 | 0.474585 | No |
| Hybrid MBO-PSO | WOA | 3 | 20 | 0.0122945 | 0.0737672 | No |
| PSO | WOA | 5 | 18 | 0.091753 | 0.458765 | No |

## Interpretation notes
- The Friedman test evaluates an overall difference among algorithms.
- Pairwise Wilcoxon tests compare function-level mean scores, not individual runs.
- Holm-adjusted p-values control family-wise error across the 15 pairwise tests.
- This benchmark suite is a selected set of 23 classical functions, not an official CEC suite.
- Statistical significance does not by itself establish universal superiority.
- Runtime comparisons should be interpreted with the hardware and software environment documented.
