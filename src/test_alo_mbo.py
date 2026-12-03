
import numpy as np

from src.alo_mbo import ALOMBO
from src.benchmarks import sphere


def run_experiment(seed):

    optimizer = ALOMBO(
        objective=sphere,
        lower_bound=-100,
        upper_bound=100,
        dimensions=30,
        population_size=21,
        neighbors_count=3,
        shared_neighbors=1,
        tours=10,
        max_evaluations=10000,
        seed=seed,
    )

    return optimizer.solve()


def main():

    seeds = list(range(10))
    results = []

    print("ALO-MBO MULTI-SEED EXPERIMENT")
    print("=" * 55)

    for seed in seeds:

        result = run_experiment(seed)

        fitness = result["best_fitness"]
        results.append(fitness)

        print(
            f"Seed {seed:02d} | "
            f"Best Fitness: {fitness:.10f} | "
            f"Evaluations: {result['evaluations']}"
        )

    results = np.asarray(results)

    print("\n" + "=" * 55)
    print("STATISTICAL RESULTS")
    print("-" * 55)

    print("Number of runs:", len(results))
    print("Best result:", np.min(results))
    print("Worst result:", np.max(results))
    print("Mean:", np.mean(results))
    print("Standard deviation:", np.std(results))
    print("Median:", np.median(results))

    print("=" * 55)


if __name__ == "__main__":
    main()
