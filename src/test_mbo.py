import numpy as np
from src.mbo import MBO
from src.benchmarks import sphere

def run_experiment():
    seeds = list(range(10))
    results = []

    print("MBO MULTI-SEED EXPERIMENT (HYBRID MBO-PSO)")
    print("=" * 55)

    for seed in seeds:
        optimizer = MBO(
            objective=sphere,
            bounds=(-100, 100),
            dimensions=30,
            population_size=50,
            neighbors_count=10,
            shared_neighbors=2,
            tours=10,
            max_evaluations=10000,
            seed=seed,
        )

        result = optimizer.solve()
        fitness = result["best_fitness"]
        results.append(fitness)

        print(
            f"Seed {seed:02d} | "
            f"Best Fitness: {fitness:.10f} | "
            f"Evaluations: {result['evaluations']}"
        )

    results = np.array(results)

    print("\n" + "=" * 55)
    print("FINAL STATISTICS")
    print("=" * 55)

    print(f"Best:   {np.min(results):.10f}")
    print(f"Worst:  {np.max(results):.10f}")
    print(f"Mean:   {np.mean(results):.10f}")
    print(f"Std:    {np.std(results):.10f}")
    print(f"Median: {np.median(results):.10f}")

if __name__ == "__main__":
    run_experiment()