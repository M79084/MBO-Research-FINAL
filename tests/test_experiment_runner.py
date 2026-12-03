import numpy as np
import pytest

from src.run_full_experiments import ALGORITHMS, run_one
from src.benchmarks import BENCHMARK_BY_NAME


@pytest.mark.parametrize("algorithm_name", list(ALGORITHMS))
def test_all_algorithms_obey_exact_fe_budget(algorithm_name):
    benchmark = BENCHMARK_BY_NAME["Sphere"]
    row, curve = run_one(
        algorithm_name, benchmark, dimensions=5,
        population_size=9, max_evaluations=73, seed=11
    )
    assert row["evaluations"] == 73
    assert len(curve) == 73
    assert np.all(np.isfinite(curve))
    assert np.all(np.diff(curve) <= 1e-12)


@pytest.mark.parametrize("algorithm_name", list(ALGORITHMS))
def test_all_algorithms_are_reproducible(algorithm_name):
    benchmark = BENCHMARK_BY_NAME["Ackley"]
    first, _ = run_one(
        algorithm_name, benchmark, 4, 9, 81, 123
    )
    second, _ = run_one(
        algorithm_name, benchmark, 4, 9, 81, 123
    )
    assert first["best_fitness"] == second["best_fitness"]
