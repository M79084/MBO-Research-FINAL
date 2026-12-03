
import numpy as np

from src.benchmarks import BENCHMARKS
from src.mbo import MBO


def run_experiment():

    seeds = range(10)
    dimensions = 30
    max_evaluations = 10000

    results = {}

    print("=" * 75)
    print("HYBRID MBO-PSO MULTI-BENCHMARK EXPERIMENT")
    print("=" * 75)

    for name, (function, lower, upper, optimum) in BENCHMARKS.items():

        scores = []

        print(f"\nFunction: {name}")
        print("-" * 75)

        for seed in seeds:

            optimizer = MBO(
                objective=function,
                bounds=(lower, upper),
                dimensions=dimensions,
                population_size=50,
                neighbors_count=10,
                shared_neighbors=2,
                tours=10,
                max_evaluations=max_evaluations,
                seed=seed
            )

            result = optimizer.solve()

            best = float(result["best_fitness"])
            scores.append(best)

            print(
                f"Seed {seed:02d} | "
                f"Best Fitness: {best:.10f} | "
                f"Evaluations: {result['evaluations']}"
            )

        scores = np.asarray(scores)

        results[name] = {
            "Best": np.min(scores),
            "Worst": np.max(scores),
            "Mean": np.mean(scores),
            "Std": np.std(scores),
            "Median": np.median(scores)
        }

        print("\nStatistics:")

        for metric, value in results[name].items():
            print(f"{metric:8s}: {value:.10f}")

    print("\n" + "=" * 75)
    print("FINAL MULTI-BENCHMARK SUMMARY")
    print("=" * 75)

    print(
        f"{'Function':<15}"
        f"{'Best':>13}"
        f"{'Worst':>13}"
        f"{'Mean':>13}"
        f"{'Std':>13}"
        f"{'Median':>13}"
    )

    print("-" * 75)

    for name, stats in results.items():

        print(
            f"{name:<15}"
            f"{stats['Best']:>13.5f}"
            f"{stats['Worst']:>13.5f}"
            f"{stats['Mean']:>13.5f}"
            f"{stats['Std']:>13.5f}"
            f"{stats['Median']:>13.5f}"
        )


if __name__ == "__main__":
    run_experiment()
