
import csv
import numpy as np
import matplotlib.pyplot as plt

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

CHECKPOINT_INTERVAL = 50

ALGORITHMS = {
    "Continuous MBO": ContinuousMBO,
    "Standard PSO": PSO,
    "Hybrid MBO-PSO": MBO,
    "AH-MBO": AH_MBO,
}


# ==========================================
# OBJECTIVE TRACKER
# ==========================================

class ObjectiveTracker:

    def __init__(self, objective):

        self.objective = objective
        self.evaluations = 0
        self.best_fitness = float("inf")

        self.evaluation_history = []
        self.best_history = []

    def __call__(self, position):

        fitness = float(self.objective(position))

        self.evaluations += 1

        if fitness < self.best_fitness:
            self.best_fitness = fitness

        self.evaluation_history.append(self.evaluations)
        self.best_history.append(self.best_fitness)

        return fitness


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
# CONVERGENCE RESAMPLING
# ==========================================

def resample_curve(tracker, checkpoints):

    evaluations = np.asarray(
        tracker.evaluation_history
    )

    best_values = np.asarray(
        tracker.best_history
    )

    indices = np.searchsorted(
        evaluations,
        checkpoints,
        side="right"
    ) - 1

    indices = np.maximum(indices, 0)

    return best_values[indices]


# ==========================================
# RUN ONE ALGORITHM
# ==========================================

def run_algorithm(
    algorithm_class,
    objective,
    bounds,
    seed
):

    tracker = ObjectiveTracker(objective)

    algorithm = create_algorithm(
        algorithm_class=algorithm_class,
        objective=tracker,
        bounds=bounds,
        seed=seed,
    )

    result = algorithm.solve()

    if tracker.evaluations != MAX_EVALUATIONS:
        raise RuntimeError(
            f"Expected {MAX_EVALUATIONS} evaluations, "
            f"got {tracker.evaluations}."
        )

    return tracker, result


# ==========================================
# MAIN EXPERIMENT
# ==========================================

def run_convergence_experiment():

    root_directory = (
        Path(__file__).resolve().parent.parent
    )

    plots_directory = (
        root_directory / "results" / "plots"
    )

    tables_directory = (
        root_directory / "results" / "tables"
    )

    plots_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    tables_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoints = np.arange(
        POPULATION_SIZE,
        MAX_EVALUATIONS + 1,
        CHECKPOINT_INTERVAL
    )

    all_csv_rows = []

    print("=" * 90)
    print("AH-MBO CONVERGENCE EXPERIMENT")
    print("=" * 90)

    print(f"Dimensions:       {DIMENSIONS}")
    print(f"Population Size:  {POPULATION_SIZE}")
    print(f"Max Evaluations:  {MAX_EVALUATIONS}")
    print(f"Independent Runs: {len(SEEDS)}")
    print(f"Checkpoint Step:  {CHECKPOINT_INTERVAL}")

    # ======================================
    # EACH BENCHMARK
    # ======================================

    for function_name, benchmark in BENCHMARKS.items():

        objective, lower, upper, optimum = benchmark
        bounds = (lower, upper)

        print("\n" + "=" * 90)
        print(f"FUNCTION: {function_name}")
        print("=" * 90)

        algorithm_curves = {}

        # ==================================
        # EACH ALGORITHM
        # ==================================

        for algorithm_name, algorithm_class in ALGORITHMS.items():

            print(f"\nRunning {algorithm_name}...")

            seed_curves = []

            for seed in SEEDS:

                tracker, result = run_algorithm(
                    algorithm_class=algorithm_class,
                    objective=objective,
                    bounds=bounds,
                    seed=seed,
                )

                curve = resample_curve(
                    tracker,
                    checkpoints
                )

                seed_curves.append(curve)

                print(
                    f"Seed {seed:02d} | "
                    f"Best: {result['best_fitness']:.10f} | "
                    f"Evaluations: {tracker.evaluations}"
                )

            # Median convergence across independent runs
            median_curve = np.median(
                np.asarray(seed_curves),
                axis=0
            )

            algorithm_curves[algorithm_name] = median_curve

            print(
                f"Median Final Fitness: "
                f"{median_curve[-1]:.10f}"
            )

        # ==================================
        # PLOT
        # ==================================

        plt.figure(figsize=(11, 7))

        for algorithm_name, curve in algorithm_curves.items():

            plt.plot(
                checkpoints,
                curve,
                label=algorithm_name,
                linewidth=2
            )

        plt.title(
            f"{function_name} - Convergence Comparison"
        )

        plt.xlabel("Objective Function Evaluations")
        plt.ylabel("Median Best Fitness")

        plt.yscale("log")

        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()

        plot_filename = (
            function_name.lower()
            + "_comparison_convergence.png"
        )

        plot_path = plots_directory / plot_filename

        plt.savefig(
            plot_path,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

        print(f"\nPlot saved: {plot_path}")

        # ==================================
        # CSV DATA
        # ==================================

        for index, evaluations in enumerate(checkpoints):

            row = {
                "Function": function_name,
                "Evaluations": int(evaluations),
            }

            for algorithm_name, curve in algorithm_curves.items():

                row[algorithm_name] = float(
                    curve[index]
                )

            all_csv_rows.append(row)

    # ======================================
    # SAVE CSV
    # ======================================

    csv_path = (
        tables_directory
        / "convergence_median.csv"
    )

    fieldnames = [
        "Function",
        "Evaluations",
        *ALGORITHMS.keys(),
    ]

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(all_csv_rows)

    # ======================================
    # FINISH
    # ======================================

    print("\n")
    print("=" * 90)
    print("CONVERGENCE EXPERIMENT COMPLETED")
    print("=" * 90)

    print(f"Plots directory:\n{plots_directory}")
    print(f"\nCSV file:\n{csv_path}")


if __name__ == "__main__":
    run_convergence_experiment()
