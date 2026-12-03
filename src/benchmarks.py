"""Deterministic, scalable benchmark functions for the MBO research project.

All functions accept a one-dimensional NumPy-compatible vector and return a
Python float. The selected 23-function suite is intended for continuous
optimization experiments at a common dimension (default: 30).

Compatibility: BENCHMARKS keeps the original project format:
    {name: (objective, lower_bound, upper_bound, known_optimum_value)}
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

Array = np.ndarray
Objective = Callable[[Array], float]


def _x(values) -> Array:
    x = np.asarray(values, dtype=float).reshape(-1)
    if x.size == 0:
        raise ValueError("A benchmark function requires at least one dimension.")
    if not np.all(np.isfinite(x)):
        raise ValueError("Benchmark input must contain only finite values.")
    return x


def sphere(values) -> float:
    x = _x(values)
    return float(np.sum(x**2))


def schwefel_222(values) -> float:
    x = _x(values)
    return float(np.sum(np.abs(x)) + np.prod(np.abs(x)))


def schwefel_12(values) -> float:
    x = _x(values)
    cumulative = np.cumsum(x)
    return float(np.sum(cumulative**2))


def schwefel_221(values) -> float:
    x = _x(values)
    return float(np.max(np.abs(x)))


def rosenbrock(values) -> float:
    x = _x(values)
    if x.size < 2:
        return float((1.0 - x[0]) ** 2)
    return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (x[:-1] - 1.0) ** 2))


def step(values) -> float:
    x = _x(values)
    return float(np.sum(np.floor(x + 0.5) ** 2))


def quartic(values) -> float:
    x = _x(values)
    weights = np.arange(1, x.size + 1, dtype=float)
    return float(np.sum(weights * x**4))


def schwefel_226(values) -> float:
    x = _x(values)
    return float(418.9828872724338 * x.size - np.sum(x * np.sin(np.sqrt(np.abs(x)))))


def rastrigin(values) -> float:
    x = _x(values)
    return float(10.0 * x.size + np.sum(x**2 - 10.0 * np.cos(2.0 * np.pi * x)))


def ackley(values) -> float:
    x = _x(values)
    n = x.size
    return float(
        -20.0 * np.exp(-0.2 * np.sqrt(np.sum(x**2) / n))
        - np.exp(np.sum(np.cos(2.0 * np.pi * x)) / n)
        + 20.0 + np.e
    )


def griewank(values) -> float:
    x = _x(values)
    indices = np.sqrt(np.arange(1, x.size + 1, dtype=float))
    return float(1.0 + np.sum(x**2) / 4000.0 - np.prod(np.cos(x / indices)))


def zakharov(values) -> float:
    x = _x(values)
    i = np.arange(1, x.size + 1, dtype=float)
    weighted = 0.5 * np.sum(i * x)
    return float(np.sum(x**2) + weighted**2 + weighted**4)


def levy(values) -> float:
    x = _x(values)
    w = 1.0 + (x - 1.0) / 4.0
    first = np.sin(np.pi * w[0]) ** 2
    middle = np.sum((w[:-1] - 1.0) ** 2 * (1.0 + 10.0 * np.sin(np.pi * w[:-1] + 1.0) ** 2)) if x.size > 1 else 0.0
    last = (w[-1] - 1.0) ** 2 * (1.0 + np.sin(2.0 * np.pi * w[-1]) ** 2)
    return float(first + middle + last)


def alpine1(values) -> float:
    x = _x(values)
    return float(np.sum(np.abs(x * np.sin(x) + 0.1 * x)))


def dixon_price(values) -> float:
    x = _x(values)
    if x.size == 1:
        return float((x[0] - 1.0) ** 2)
    i = np.arange(2, x.size + 1, dtype=float)
    return float((x[0] - 1.0) ** 2 + np.sum(i * (2.0 * x[1:] ** 2 - x[:-1]) ** 2))


def sum_squares(values) -> float:
    x = _x(values)
    return float(np.sum(np.arange(1, x.size + 1, dtype=float) * x**2))


def bent_cigar(values) -> float:
    x = _x(values)
    return float(x[0] ** 2 + 1.0e6 * np.sum(x[1:] ** 2))


def discus(values) -> float:
    x = _x(values)
    return float(1.0e6 * x[0] ** 2 + np.sum(x[1:] ** 2))


def different_powers(values) -> float:
    x = _x(values)
    exponents = 2.0 + 4.0 * np.arange(x.size, dtype=float) / max(1, x.size - 1)
    return float(np.sqrt(np.sum(np.abs(x) ** exponents)))


def happy_cat(values) -> float:
    x = _x(values)
    n = x.size
    sum_sq = np.sum(x**2)
    return float(np.abs(sum_sq - n) ** 0.25 + (0.5 * sum_sq + np.sum(x)) / n + 0.5)


def hgbat(values) -> float:
    x = _x(values)
    n = x.size
    sum_sq = np.sum(x**2)
    return float(np.sqrt(np.abs(sum_sq**2 - np.sum(x) ** 2)) + (0.5 * sum_sq + np.sum(x)) / n + 0.5)


def expanded_scaffer_f6(values) -> float:
    x = _x(values)
    y = np.roll(x, -1)
    r2 = x**2 + y**2
    numerator = np.sin(np.sqrt(r2)) ** 2 - 0.5
    denominator = (1.0 + 0.001 * r2) ** 2
    return float(np.sum(0.5 + numerator / denominator))


def salomon(values) -> float:
    x = _x(values)
    radius = np.sqrt(np.sum(x**2))
    return float(1.0 - np.cos(2.0 * np.pi * radius) + 0.1 * radius)


@dataclass(frozen=True)
class Benchmark:
    name: str
    function: Objective
    lower_bound: float
    upper_bound: float
    optimum: float
    optimum_position: str = "zero"

    def bounds(self, dimensions: int) -> tuple[Array, Array]:
        if dimensions < 1:
            raise ValueError("dimensions must be >= 1")
        return (
            np.full(dimensions, self.lower_bound, dtype=float),
            np.full(dimensions, self.upper_bound, dtype=float),
        )

    def x_opt(self, dimensions: int) -> Array:
        if dimensions < 1:
            raise ValueError("dimensions must be >= 1")
        if self.optimum_position == "ones":
            return np.ones(dimensions, dtype=float)
        if self.optimum_position == "minus_ones":
            return -np.ones(dimensions, dtype=float)
        if self.optimum_position == "schwefel":
            return np.full(dimensions, 420.9687462275036, dtype=float)
        if self.optimum_position == "dixon_price":
            i = np.arange(1, dimensions + 1, dtype=float)
            return 2.0 ** (-(2.0**i - 2.0) / (2.0**i))
        return np.zeros(dimensions, dtype=float)


# This is a selected, scalable 23-function classical suite. The literature
# does not define one unique universal set called "the 23 classical functions".
BENCHMARK_SPECS = [
    Benchmark("Sphere", sphere, -100.0, 100.0, 0.0),
    Benchmark("Schwefel 2.22", schwefel_222, -10.0, 10.0, 0.0),
    Benchmark("Schwefel 1.2", schwefel_12, -100.0, 100.0, 0.0),
    Benchmark("Schwefel 2.21", schwefel_221, -100.0, 100.0, 0.0),
    Benchmark("Rosenbrock", rosenbrock, -30.0, 30.0, 0.0, "ones"),
    Benchmark("Step", step, -100.0, 100.0, 0.0),
    Benchmark("Quartic", quartic, -1.28, 1.28, 0.0),
    Benchmark("Schwefel 2.26", schwefel_226, -500.0, 500.0, 0.0, "schwefel"),
    Benchmark("Rastrigin", rastrigin, -5.12, 5.12, 0.0),
    Benchmark("Ackley", ackley, -32.768, 32.768, 0.0),
    Benchmark("Griewank", griewank, -600.0, 600.0, 0.0),
    Benchmark("Zakharov", zakharov, -5.0, 10.0, 0.0),
    Benchmark("Levy", levy, -10.0, 10.0, 0.0, "ones"),
    Benchmark("Alpine 1", alpine1, -10.0, 10.0, 0.0),
    Benchmark("Dixon-Price", dixon_price, -10.0, 10.0, 0.0, "dixon_price"),
    Benchmark("Sum Squares", sum_squares, -10.0, 10.0, 0.0),
    Benchmark("Bent Cigar", bent_cigar, -100.0, 100.0, 0.0),
    Benchmark("Discus", discus, -100.0, 100.0, 0.0),
    Benchmark("Different Powers", different_powers, -1.0, 1.0, 0.0),
    Benchmark("HappyCat", happy_cat, -2.0, 2.0, 0.0, "minus_ones"),
    Benchmark("HGBat", hgbat, -2.0, 2.0, 0.0, "minus_ones"),
    Benchmark("Expanded Scaffer F6", expanded_scaffer_f6, -100.0, 100.0, 0.0),
    Benchmark("Salomon", salomon, -100.0, 100.0, 0.0),
]

BENCHMARKS = {
    item.name: (item.function, item.lower_bound, item.upper_bound, item.optimum)
    for item in BENCHMARK_SPECS
}
BENCHMARK_BY_NAME = {item.name: item for item in BENCHMARK_SPECS}


def validate_benchmarks(dimensions: int = 30, tolerance: float = 1e-7) -> dict[str, float]:
    """Evaluate every known optimum; return measured residuals by function."""
    residuals: dict[str, float] = {}
    for benchmark in BENCHMARK_SPECS:
        point = benchmark.x_opt(dimensions)
        value = float(benchmark.function(point))
        residuals[benchmark.name] = value - benchmark.optimum
        if not np.isfinite(value) or abs(residuals[benchmark.name]) > tolerance:
            raise AssertionError(
                f"{benchmark.name}: expected optimum {benchmark.optimum}, got {value}"
            )
    return residuals


if __name__ == "__main__":
    print(f"Validating {len(BENCHMARK_SPECS)} benchmark functions at D=30")
    errors = validate_benchmarks(30)
    for name, error in errors.items():
        print(f"{name:<22} optimum residual: {error:.3e}")
    print("All benchmark optimum checks passed.")
