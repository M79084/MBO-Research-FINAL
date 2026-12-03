"""
Statistical analysis for the MBO research full-experiment results.

Expected input:
    results/full_experiments/full/raw_runs.csv

Run from the project root:
    py -m src.analyze_experiments

Dependencies:
    numpy, pandas, scipy, matplotlib
"""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = ROOT / "results" / "full_experiments" / "full"
OUTPUT_DIR = ROOT / "results" / "statistical_analysis"

EXPECTED_FUNCTIONS = 23
EXPECTED_ALGORITHMS = 6
EXPECTED_RUNS = 30
EXPECTED_FE = 10_000


def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, returned in original order."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adjusted_sorted = np.empty(m, dtype=float)
    running_max = 0.0

    for rank, idx in enumerate(order):
        value = min(1.0, (m - rank) * p[idx])
        running_max = max(running_max, value)
        adjusted_sorted[rank] = running_max

    adjusted = np.empty(m, dtype=float)
    adjusted[order] = adjusted_sorted
    return adjusted.tolist()


def validate_data(raw: pd.DataFrame) -> None:
    required = {
        "algorithm", "function", "seed", "dimension",
        "population_size", "evaluations", "best_fitness",
        "runtime_seconds",
    }
    missing_columns = required - set(raw.columns)
    if missing_columns:
        raise ValueError(f"Missing columns in raw_runs.csv: {sorted(missing_columns)}")

    if raw.duplicated(["function", "algorithm", "seed"]).any():
        raise ValueError("Duplicate function/algorithm/seed rows detected.")

    if raw[list(required)].isna().any().any():
        raise ValueError("Missing values detected in required columns.")

    if not np.isfinite(raw["best_fitness"]).all():
        raise ValueError("Non-finite best_fitness values detected.")

    if not np.isfinite(raw["runtime_seconds"]).all():
        raise ValueError("Non-finite runtime values detected.")

    algorithms = sorted(raw["algorithm"].unique())
    functions = sorted(raw["function"].unique())
    seeds = sorted(raw["seed"].unique())

    expected_rows = len(algorithms) * len(functions) * len(seeds)
    if len(raw) != expected_rows:
        raise ValueError(
            f"Unexpected row count: {len(raw)}; expected complete grid has {expected_rows}."
        )

    if len(algorithms) != EXPECTED_ALGORITHMS:
        raise ValueError(f"Expected {EXPECTED_ALGORITHMS} algorithms; found {len(algorithms)}.")
    if len(functions) != EXPECTED_FUNCTIONS:
        raise ValueError(f"Expected {EXPECTED_FUNCTIONS} functions; found {len(functions)}.")
    if len(seeds) != EXPECTED_RUNS:
        raise ValueError(f"Expected {EXPECTED_RUNS} seeds; found {len(seeds)}.")
    if not (raw["evaluations"] == EXPECTED_FE).all():
        raise ValueError(f"Not all runs used exactly {EXPECTED_FE} evaluations.")

    if raw["dimension"].nunique() != 1 or raw["population_size"].nunique() != 1:
        raise ValueError("Dimension or population size is inconsistent across runs.")

    print("DATA VALIDATION: PASSED")
    print(f"  Functions: {len(functions)}")
    print(f"  Algorithms: {len(algorithms)}")
    print(f"  Seeds per combination: {len(seeds)}")
    print(f"  Total runs: {len(raw)}")
    print(f"  Dimension: {raw['dimension'].iloc[0]}")
    print(f"  Population: {raw['population_size'].iloc[0]}")
    print(f"  FE budget: {EXPECTED_FE}")


def main() -> None:
    input_path = INPUT_DIR / "raw_runs.csv"
    if not input_path.exists():
        raise FileNotFoundError(
            f"Cannot find {input_path}. Extract/copy the full results into "
            "'results/full_experiments/full/'."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(input_path)
    validate_data(raw)

    # One observation per function and algorithm: mean over 30 independent runs.
    per_function = (
        raw.groupby(["function", "algorithm"], as_index=False)
        .agg(
            mean_fitness=("best_fitness", "mean"),
            std_fitness=("best_fitness", "std"),
            median_fitness=("best_fitness", "median"),
            best_fitness=("best_fitness", "min"),
            worst_fitness=("best_fitness", "max"),
            mean_runtime_seconds=("runtime_seconds", "mean"),
        )
    )

    algorithms = sorted(raw["algorithm"].unique())
    functions = sorted(raw["function"].unique())
    wide = per_function.pivot(
        index="function", columns="algorithm", values="mean_fitness"
    )[algorithms]

    # Friedman: functions are blocks, algorithms are treatments.
    friedman = friedmanchisquare(*[wide[a].to_numpy() for a in algorithms])

    # Lower fitness is better for the benchmark suite.
    ranks = wide.rank(axis=1, method="average", ascending=True)
    average_ranks = ranks.mean(axis=0).sort_values()
    rank_table = pd.DataFrame({
        "algorithm": average_ranks.index,
        "average_rank": average_ranks.values,
        "functions_won": [
            int((wide.idxmin(axis=1) == algorithm).sum())
            for algorithm in average_ranks.index
        ],
    })
    rank_table.to_csv(OUTPUT_DIR / "average_ranks.csv", index=False)

    # Paired Wilcoxon post-hoc tests across the 23 function-level mean scores.
    pair_results = []
    for alg_a, alg_b in itertools.combinations(algorithms, 2):
        result = wilcoxon(
            wide[alg_a].to_numpy(),
            wide[alg_b].to_numpy(),
            alternative="two-sided",
            zero_method="wilcox",
            method="auto",
        )
        a_wins = int((wide[alg_a] < wide[alg_b]).sum())
        b_wins = int((wide[alg_a] > wide[alg_b]).sum())
        ties = int((wide[alg_a] == wide[alg_b]).sum())
        pair_results.append({
            "algorithm_a": alg_a,
            "algorithm_b": alg_b,
            "wilcoxon_statistic": float(result.statistic),
            "p_value": float(result.pvalue),
            "a_better_functions": a_wins,
            "b_better_functions": b_wins,
            "ties": ties,
        })

    adjusted = holm_adjust([row["p_value"] for row in pair_results])
    for row, p_adj in zip(pair_results, adjusted):
        row["holm_adjusted_p"] = p_adj
        row["significant_0_05_after_holm"] = bool(p_adj < 0.05)

    pairwise = pd.DataFrame(pair_results)
    pairwise.to_csv(OUTPUT_DIR / "wilcoxon_holm_pairwise.csv", index=False)

    per_function.to_csv(OUTPUT_DIR / "per_function_statistics.csv", index=False)

    # Compact, reproducible text report.
    report_lines = [
        "# Statistical Analysis of Full MBO Benchmark Experiments",
        "",
        "## Experimental data",
        f"- Functions: {len(functions)}",
        f"- Algorithms: {len(algorithms)}",
        f"- Independent runs per function/algorithm: {raw['seed'].nunique()}",
        f"- Total runs: {len(raw)}",
        f"- Dimension: {raw['dimension'].iloc[0]}",
        f"- Population size: {raw['population_size'].iloc[0]}",
        f"- Function evaluations per run: {EXPECTED_FE}",
        "",
        "## Friedman test",
        f"- Statistic: {friedman.statistic:.10g}",
        f"- p-value: {friedman.pvalue:.10g}",
        f"- Significant at alpha=0.05: {'Yes' if friedman.pvalue < 0.05 else 'No'}",
        "",
        "## Average ranks (lower is better)",
        "| Algorithm | Average rank | Functions won |",
        "|---|---:|---:|",
    ]
    for row in rank_table.itertuples(index=False):
        report_lines.append(
            f"| {row.algorithm} | {row.average_rank:.4f} | {row.functions_won} |"
        )

    report_lines += [
        "",
        "## Pairwise Wilcoxon tests with Holm correction",
        "The paired observations are the 23 function-level mean fitness values. "
        "Lower fitness is better. The Holm correction is applied across all 15 pairs.",
        "",
        "| Algorithm A | Algorithm B | A better | B better | p-value | Holm p | Significant |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for row in pairwise.itertuples(index=False):
        report_lines.append(
            f"| {row.algorithm_a} | {row.algorithm_b} | "
            f"{row.a_better_functions} | {row.b_better_functions} | "
            f"{row.p_value:.6g} | {row.holm_adjusted_p:.6g} | "
            f"{'Yes' if row.significant_0_05_after_holm else 'No'} |"
        )

    report_lines += [
        "",
        "## Interpretation notes",
        "- The Friedman test evaluates an overall difference among algorithms.",
        "- Pairwise Wilcoxon tests compare function-level mean scores, not individual runs.",
        "- Holm-adjusted p-values control family-wise error across the 15 pairwise tests.",
        "- This benchmark suite is a selected set of 23 classical functions, not an official CEC suite.",
        "- Statistical significance does not by itself establish universal superiority.",
        "- Runtime comparisons should be interpreted with the hardware and software environment documented.",
        "",
    ]
    (OUTPUT_DIR / "statistical_report.md").write_text(
        "\n".join(report_lines), encoding="utf-8"
    )

    # Average-rank plot.
    plot_data = rank_table.sort_values("average_rank", ascending=True)
    plt.figure(figsize=(9, 5))
    plt.barh(plot_data["algorithm"], plot_data["average_rank"])
    plt.xlabel("Average rank (lower is better)")
    plt.ylabel("Algorithm")
    plt.title("Average Friedman Ranks Across 23 Benchmark Functions")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "average_ranks.png", dpi=180)
    plt.close()

    print("\nFRIEDMAN TEST")
    print(f"  Statistic: {friedman.statistic:.8f}")
    print(f"  p-value:   {friedman.pvalue:.8e}")
    print("\nAVERAGE RANKS (lower is better)")
    print(rank_table.to_string(index=False))
    print("\nPAIRWISE WILCOXON + HOLM")
    print(pairwise.to_string(index=False))
    print(f"\nAnalysis files saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
