import numpy as np
import pytest

from src.gwo import GWO
from src.woa import WOA


@pytest.mark.parametrize("optimizer_class", [GWO, WOA])
def test_optimizer_respects_evaluation_budget(optimizer_class):
    optimizer = optimizer_class(
        objective=lambda x: np.sum(x ** 2),
        bounds=(-5.0, 5.0),
        dimensions=5,
        population_size=10,
        max_evaluations=137,
        seed=42,
    )
    result = optimizer.solve()

    assert result["evaluations"] == 137
    assert len(result["history"]) == 137
    assert np.isfinite(result["best_fitness"])
    assert result["best_position"].shape == (5,)


@pytest.mark.parametrize("optimizer_class", [GWO, WOA])
def test_optimizer_is_reproducible(optimizer_class):
    kwargs = dict(
        objective=lambda x: np.sum(x ** 2),
        bounds=(-5.0, 5.0),
        dimensions=4,
        population_size=8,
        max_evaluations=80,
        seed=7,
    )
    first = optimizer_class(**kwargs).solve()
    second = optimizer_class(**kwargs).solve()

    assert first["best_fitness"] == second["best_fitness"]
    np.testing.assert_array_equal(first["best_position"], second["best_position"])


def test_gwo_requires_at_least_three_wolves():
    with pytest.raises(ValueError):
        GWO(lambda x: np.sum(x ** 2), (-1, 1), 3, population_size=2)
