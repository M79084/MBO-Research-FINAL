
import numpy as np

from src.benchmarks import BENCHMARKS
from src.mbo import MBO
from src.continuous_mbo import ContinuousMBO
from src.pso import PSO


def run_comparison():

    seeds = range(10)
    dimensions = 30
    max_evaluations = 10000
    population_size = 50

    algorithms = {
        "Continuous MBO": ContinuousMBO,
        "Standard PSO": PSO,
        "Hybrid MBO-PSO": MBO,
    }

    all_results = {}

    print("=" * 95)
    print("COMPARATIVE STUDY: MBO vs PSO vs HYBRID MBO-PSO")
    print("=" * 95)

    for function_name, (
        objective, lower, upper, optimum
    ) in BENCHMARKS.items():

        all_results[function_name] = {}

        print(f"\n\nFUNCTION: {function_name}")
        print("=" * 95)

        for algorithm_name, algorithm_class in algorithms.items():

            scores = []

            print(f"\nAlgorithm: {algorithm_name}")
            print("-" * 70)

            for seed in seeds:

                common_parameters = {
                    "objective": objective,
                    "bounds": (lower, upper),
                    "dimensions": dimensions,
                    "max_evaluations": max_evaluations,
                    "seed": seed,
                }

                if algorithm_class is PSO:
                    optimizer = PSO(
                        **common_parameters,
                        population_size=population_size,
                    )
                else:
                    optimizer = algorithm_class(
                        **common_parameters,
                        population_size=population_size,
                        neighbors_count=10,
                        shared_neighbors=2,
                        tours=10,
                    )

                result = optimizer.solve()

                fitness = float(result["best_fitness"])
                scores.append(fitness)

                print(
                    f"Seed {seed:02d} | "
                    f"Best: {fitness:.10f} | "
                    f"Evaluations: {result['evaluations']}"
                )

            scores = np.asarray(scores)

            statistics = {
                "Best": np.min(scores),
                "Worst": np.max(scores),
                "Mean": np.mean(scores),
                "Std": np.std(scores),
                "Median": np.median(scores),
            }

            all_results[function_name][algorithm_name] = statistics

            print("\nStatistics:")

            for metric, value in statistics.items():
                print(f"{metric:8s}: {value:.10f}")

    print("\n\n" + "=" * 105)
    print("FINAL COMPARATIVE RESULTS")
    print("=" * 105)

    print(
        f"{'Function':<13}"
        f"{'Algorithm':<20}"
        f"{'Best':>13}"
        f"{'Mean':>13}"
        f"{'Std':>13}"
        f"{'Median':>13}"
    )

    print("-" * 105)

    for function_name, algorithm_results in all_results.items():

        for algorithm_name, stats in algorithm_results.items():

            print(
                f"{function_name:<13}"
                f"{algorithm_name:<20}"
                f"{stats['Best']:>13.5f}"
                f"{stats['Mean']:>13.5f}"
                f"{stats['Std']:>13.5f}"
                f"{stats['Median']:>13.5f}"
            )

        print("-" * 105)


if __name__ == "__main__":
    run_comparison()
