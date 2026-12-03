"""Reproducible multi-algorithm benchmark runner for MBO-Research.

Run a quick smoke experiment:
    py -m src.run_full_experiments --mode pilot

Run the complete benchmark suite:
    py -m src.run_full_experiments --mode full
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from src.ah_mbo import AH_MBO
from src.benchmarks import BENCHMARK_SPECS
from src.continuous_mbo import ContinuousMBO
from src.gwo import GWO
from src.mbo import MBO
from src.pso import PSO
from src.woa import WOA


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "full_experiments"

ALGORITHMS = {
    "Continuous MBO": ContinuousMBO,
    "Hybrid MBO-PSO": MBO,
    "AH-MBO": AH_MBO,
    "PSO": PSO,
    "GWO": GWO,
    "WOA": WOA,
}


class ObjectiveTracker:
    """Wrap an objective and record best-so-far after every function call."""

    def __init__(self, function):
        self.function = function
        self.best_history = []
        self.best = float("inf")
        self.calls = 0

    def __call__(self, position):
        value = float(self.function(np.asarray(position, dtype=float)))
        if not np.isfinite(value):
            value = float("inf")
        self.calls += 1
        if value < self.best:
            self.best = value
        self.best_history.append(self.best)
        return value


def build_optimizer(name, objective, benchmark, dimensions, population_size,
                    max_evaluations, seed):
    bounds = (benchmark.lower_bound, benchmark.upper_bound)
    common = dict(
        objective=objective,
        bounds=bounds,
        dimensions=dimensions,
        population_size=population_size,
        max_evaluations=max_evaluations,
        seed=seed,
    )
    if name in ("Continuous MBO", "Hybrid MBO-PSO", "AH-MBO"):
        common.update(
            neighbors_count=3,
            shared_neighbors=1,
            tours=10,
        )
    return ALGORITHMS[name](**common)


def run_one(name, benchmark, dimensions, population_size, max_evaluations, seed):
    tracker = ObjectiveTracker(benchmark.function)
    optimizer = build_optimizer(
        name, tracker, benchmark, dimensions, population_size,
        max_evaluations, seed
    )
    start = time.perf_counter()
    result = optimizer.solve()
    elapsed = time.perf_counter() - start

    # The tracker counts actual objective calls, independently of optimizer
    # bookkeeping, so FE equality is explicitly verified.
    if tracker.calls != max_evaluations:
        raise RuntimeError(
            f"{name} on {benchmark.name}, seed={seed}: "
            f"objective calls {tracker.calls} != budget {max_evaluations}"
        )
    if result["evaluations"] != max_evaluations:
        raise RuntimeError(
            f"{name} on {benchmark.name}, seed={seed}: "
            f"reported evaluations {result['evaluations']} != budget {max_evaluations}"
        )
    curve = np.asarray(tracker.best_history, dtype=float)
    if curve.size != max_evaluations or np.any(np.diff(curve) > 1e-12):
        raise RuntimeError("Invalid best-so-far convergence history")

    return {
        "algorithm": name,
        "function": benchmark.name,
        "seed": int(seed),
        "dimension": int(dimensions),
        "population_size": int(population_size),
        "evaluations": int(result["evaluations"]),
        "best_fitness": float(result["best_fitness"]),
        "runtime_seconds": float(elapsed),
    }, curve


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def make_plots(curves_by_pair, raw_by_pair, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    for function_name, benchmark_curves in curves_by_pair.items():
        # One convergence chart per benchmark, comparing all algorithms.
        plt.figure(figsize=(9, 5.5))
        for algorithm_name, curves in benchmark_curves.items():
            median_curve = np.median(np.vstack(curves), axis=0)
            plt.plot(np.arange(1, len(median_curve) + 1), median_curve,
                     label=algorithm_name, linewidth=1.5)
        plt.yscale("symlog", linthresh=1e-12)
        plt.xlabel("Function evaluations (FE)")
        plt.ylabel("Best-so-far fitness")
        plt.title(f"Convergence comparison — {function_name}")
        plt.grid(True, alpha=0.25)
        plt.legend(fontsize=8)
        plt.tight_layout()
        safe_name = "".join(c.lower() if c.isalnum() else "_" for c in function_name)
        plt.savefig(plot_dir / f"{safe_name}_convergence.png", dpi=160)
        plt.close()

        # One boxplot per benchmark from independent final-run outcomes.
        labels = list(raw_by_pair[function_name])
        data = [raw_by_pair[function_name][label] for label in labels]
        plt.figure(figsize=(9, 5.5))
        plt.boxplot(data, labels=labels, showfliers=True)
        plt.yscale("symlog", linthresh=1e-12)
        plt.ylabel("Final best fitness")
        plt.title(f"Final fitness distribution — {function_name}")
        plt.xticks(rotation=20, ha="right")
        plt.grid(True, axis="y", alpha=0.25)
        plt.tight_layout()
        plt.savefig(plot_dir / f"{safe_name}_boxplot.png", dpi=160)
        plt.close()


def execute(mode="pilot", dimensions=None, population_size=None,
            max_evaluations=None, runs=None, seeds=None):
    if mode == "pilot":
        selected_names = {"Sphere", "Rastrigin", "Rosenbrock"}
        benchmarks = [b for b in BENCHMARK_SPECS if b.name in selected_names]
        dimensions = 10 if dimensions is None else dimensions
        population_size = 21 if population_size is None else population_size
        max_evaluations = 1200 if max_evaluations is None else max_evaluations
        seeds = list(range(3)) if seeds is None else list(seeds)
    elif mode == "full":
        benchmarks = list(BENCHMARK_SPECS)
        dimensions = 30 if dimensions is None else dimensions
        population_size = 50 if population_size is None else population_size
        max_evaluations = 10000 if max_evaluations is None else max_evaluations
        seeds = list(range(30)) if seeds is None else list(seeds)
    else:
        raise ValueError("mode must be 'pilot' or 'full'")

    if runs is not None:
        seeds = list(range(runs))
    if not seeds:
        raise ValueError("At least one seed is required")

    output_dir = RESULTS / mode
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_rows = []
    summary_rows = []
    convergence_rows = []
    curves_by_pair = {}
    raw_by_pair = {}

    total = len(benchmarks) * len(ALGORITHMS) * len(seeds)
    completed = 0
    print(f"Mode: {mode} | Functions: {len(benchmarks)} | Algorithms: "
          f"{len(ALGORITHMS)} | Runs: {len(seeds)} | Total: {total}")
    print(f"D={dimensions}, population={population_size}, FE={max_evaluations}")

    for benchmark in benchmarks:
        curves_by_pair[benchmark.name] = {}
        raw_by_pair[benchmark.name] = {}
        for algorithm_name in ALGORITHMS:
            values = []
            curves = []
            runtimes = []
            for seed in seeds:
                row, curve = run_one(
                    algorithm_name, benchmark, dimensions,
                    population_size, max_evaluations, seed
                )
                raw_rows.append(row)
                values.append(row["best_fitness"])
                runtimes.append(row["runtime_seconds"])
                curves.append(curve)
                completed += 1
                print(f"[{completed:>4}/{total}] {benchmark.name:<22} "
                      f"{algorithm_name:<18} seed={seed:02d} "
                      f"best={row['best_fitness']:.8g}")

            values_array = np.asarray(values, dtype=float)
            curve_matrix = np.vstack(curves)
            summary_rows.append({
                "function": benchmark.name,
                "algorithm": algorithm_name,
                "dimension": dimensions,
                "population_size": population_size,
                "runs": len(seeds),
                "evaluation_budget": max_evaluations,
                "mean": float(np.mean(values_array)),
                "std": float(np.std(values_array, ddof=1)) if len(values_array) > 1 else 0.0,
                "best": float(np.min(values_array)),
                "worst": float(np.max(values_array)),
                "median": float(np.median(values_array)),
                "mean_runtime_seconds": float(np.mean(runtimes)),
                "known_optimum": benchmark.optimum,
            })
            curves_by_pair[benchmark.name][algorithm_name] = curves
            raw_by_pair[benchmark.name][algorithm_name] = values_array.tolist()

            median_curve = np.median(curve_matrix, axis=0)
            mean_curve = np.mean(curve_matrix, axis=0)
            for fe in range(max_evaluations):
                convergence_rows.append({
                    "function": benchmark.name,
                    "algorithm": algorithm_name,
                    "FE": fe + 1,
                    "median_best": float(median_curve[fe]),
                    "mean_best": float(mean_curve[fe]),
                })

    write_csv(output_dir / "raw_runs.csv", raw_rows)
    write_csv(output_dir / "summary.csv", summary_rows)
    write_csv(output_dir / "convergence.csv", convergence_rows)
    make_plots(curves_by_pair, raw_by_pair, output_dir)

    metadata = {
        "mode": mode,
        "functions": [b.name for b in benchmarks],
        "algorithms": list(ALGORITHMS),
        "seeds": seeds,
        "dimensions": dimensions,
        "population_size": population_size,
        "max_evaluations": max_evaluations,
        "total_runs": total,
        "note": (
            "Selected 23-function classical suite; not a uniquely standardized "
            "official 23-function benchmark set. Continuous MBO is the project's "
            "Gaussian-perturbation baseline; Hybrid MBO-PSO and AH-MBO are "
            "continuous adaptations, not the original permutation MBO."
        ),
    }
    (output_dir / "experiment_config.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print("\nExperiment completed.")
    print(f"Results directory: {output_dir}")
    print(f"Raw runs: {output_dir / 'raw_runs.csv'}")
    print(f"Summary: {output_dir / 'summary.csv'}")
    print(f"Convergence: {output_dir / 'convergence.csv'}")
    print(f"Plots: {output_dir / 'plots'}")
    return output_dir


def main():
    parser = argparse.ArgumentParser(description="MBO research experiment runner")
    parser.add_argument("--mode", choices=("pilot", "full"), default="pilot")
    parser.add_argument("--dimensions", type=int)
    parser.add_argument("--population", type=int)
    parser.add_argument("--fe", type=int)
    parser.add_argument("--runs", type=int)
    args = parser.parse_args()
    execute(
        mode=args.mode,
        dimensions=args.dimensions,
        population_size=args.population,
        max_evaluations=args.fe,
        runs=args.runs,
    )


if __name__ == "__main__":
    main()
