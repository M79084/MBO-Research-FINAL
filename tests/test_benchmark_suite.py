import numpy as np
import pytest

from src.benchmarks import BENCHMARK_SPECS, BENCHMARKS, validate_benchmarks


def test_suite_contains_23_functions():
    assert len(BENCHMARK_SPECS) == 23
    assert len(BENCHMARKS) == 23


def test_all_known_optima_at_30_dimensions():
    residuals = validate_benchmarks(dimensions=30, tolerance=1e-7)
    assert len(residuals) == 23


@pytest.mark.parametrize("dimensions", [1, 2, 10, 30])
def test_functions_return_finite_values(dimensions):
    x = np.full(dimensions, 0.25)
    for objective, lower, upper, optimum in BENCHMARKS.values():
        value = objective(x)
        assert isinstance(value, float)
        assert np.isfinite(value)


def test_original_five_names_remain_available():
    for name in ("Sphere", "Rastrigin", "Ackley", "Rosenbrock", "Griewank"):
        assert name in BENCHMARKS


def test_invalid_non_finite_input_is_rejected():
    objective = BENCHMARKS["Sphere"][0]
    with pytest.raises(ValueError):
        objective([0.0, np.nan])
