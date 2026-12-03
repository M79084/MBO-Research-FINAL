
import csv
import numpy as np

from pathlib import Path

from src.benchmarks import BENCHMARKS
from src.continuous_mbo import ContinuousMBO
from src.mbo import MBO
from src.pso import PSO
from src.ah_mbo import AH_MBO


# ==========================================
# EXPERIMENT CONFIGURATION
# ==========================================

SEEDS = range(10)

DIMENSIONS = 30
POPULATION_SIZE = 50
MAX_EVALUATIONS = 10000

NEIGHBORS_COUNT = 10
SHARED_NEIGHBORS = 2
TOURS = 10

ALGORITHMS = {
    "Continuous MBO": ContinuousMBO,
    "Standard PSO": PSO,
    "Hybrid MBO-PSO": MBO,
    "AH-MBO": AH_MBO,
}


# ==========================================
# ALGORITHM FACTORY
# ==========================================

def create_algorithm(
    algorithm_class,
    objective,
    bounds,
    seed
):
    common_parameters = {
        "objective": objective,
        "bounds": bounds,
        "dimensions": DIMENSIONS,
        "population_size": POPULATION_SIZE,
        "max_evaluations": MAX_EVALUATIONS,
        "seed": seed,
    }

    if algorithm_class is PSO:
        return PSO(**common_parameters)

    return algorithm_class(
        **common_parameters,
        neighbors_count=NEIGHBORS_COUNT,
        shared_neighbors=SHARED_NEIGHBORS,
        tours=TOURS,
    )


# ==========================================
# STATISTICS
# ==========================================

def calculate_statistics(values):

    values = np.asarray(values, dtype=float)

    return {
        "best": np.min(values),
        "worst": np.max(values),
        "mean": np.mean(values),
        "std": np.std(values),
        "median": np.median(values),
    }


# ==========================================
# MAIN EXPERIMENT
# ==========================================

def run_experiment():

    all_results = []

    print("=" * 90)
    print("AH-MBO COMPARATIVE EXPERIMENT")
    print("=" * 90)

    print(f"Dimensions:       {DIMENSIONS}")
    print(f"Population Size:  {POPULATION_SIZE}")
    print(f"Max Evaluations:  {MAX_EVALUATIONS}")
    print(f"Independent Runs: {len(SEEDS)}")

    print("=" * 90)

    for function_name, benchmark in BENCHMARKS.items():

        objective, lower, upper, optimum = benchmark

        bounds = (lower, upper)

        print(f"\nFUNCTION: {function_name}")
        print("-" * 90)

        for algorithm_name, algorithm_class in ALGORITHMS.items():

            fitness_values = []

            print(f"\nRunning {algorithm_name}...")

            for seed in SEEDS:

                algorithm = create_algorithm(
                    algorithm_class=algorithm_class,
                    objective=objective,
                    bounds=bounds,
                    seed=seed,
                )

                result = algorithm.solve()

                fitness = result["best_fitness"]

                fitness_values.append(fitness)

                if result["evaluations"] != MAX_EVALUATIONS:
                    raise RuntimeError(
                        f"{algorithm_name} used "
                        f"{result['evaluations']} evaluations "
                        f"instead of {MAX_EVALUATIONS}."
                    )

                print(
                    f"Seed {seed:02d} | "
                    f"Best Fitness: {fitness:.10f} | "
                    f"Evaluations: {result['evaluations']}"
                )

            stats = calculate_statistics(fitness_values)

            row = {
                "Function": function_name,
                "Algorithm": algorithm_name,
                "Best": stats["best"],
                "Worst": stats["worst"],
                "Mean": stats["mean"],
                "Std": stats["std"],
                "Median": stats["median"],
                "Optimum": optimum,
            }

            all_results.append(row)

            print("\nSUMMARY")
            print(f"Best:   {stats['best']:.10f}")
            print(f"Worst:  {stats['worst']:.10f}")
            print(f"Mean:   {stats['mean']:.10f}")
            print(f"Std:    {stats['std']:.10f}")
            print(f"Median: {stats['median']:.10f}")

    # ======================================
    # SAVE CSV
    # ======================================

    output_directory = (
        Path(__file__).resolve().parent.parent
        / "results"
        / "tables"
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = (
        output_directory
        / "ah_mbo_comparison.csv"
    )

    fieldnames = [
        "Function",
        "Algorithm",
        "Best",
        "Worst",
        "Mean",
        "Std",
        "Median",
        "Optimum",
    ]

    with output_file.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(all_results)

    # ======================================
    # FINAL TABLE
    # ======================================

    print("\n")
    print("=" * 110)
    print("FINAL COMPARISON TABLE")
    print("=" * 110)

    header = (
        f"{'Function':<14}"
        f"{'Algorithm':<20}"
        f"{'Best':>16}"
        f"{'Mean':>16}"
        f"{'Std':>16}"
        f"{'Median':>16}"
    )

    print(header)
    print("-" * 110)

    for row in all_results:

        print(
            f"{row['Function']:<14}"
            f"{row['Algorithm']:<20}"
            f"{row['Best']:>16.6f}"
            f"{row['Mean']:>16.6f}"
            f"{row['Std']:>16.6f}"
            f"{row['Median']:>16.6f}"
        )

    print("=" * 110)

    print(f"\nResults saved to:\n{output_file}")


if __name__ == "__main__":
    run_experiment()
