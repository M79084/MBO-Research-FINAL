import numpy as np

from src.engineering_problems import PRESSURE_VESSEL, WELDED_BEAM


def test_welded_beam_objective_matches_reference_design_value():
    x = np.array([0.2057296, 3.470489, 9.036624, 0.2057296])
    assert abs(WELDED_BEAM.objective(x) - 1.724852) < 1e-5


def test_welded_beam_constraints_are_finite():
    result = WELDED_BEAM.evaluate([0.3, 4.0, 8.0, 0.5])
    assert np.isfinite(result["objective"])
    assert np.all(np.isfinite(result["constraints"]))
    assert np.isfinite(result["penalized_fitness"])


def test_pressure_vessel_thicknesses_are_rounded_up_to_sixteenth_inch():
    design = PRESSURE_VESSEL.project([0.813, 0.438, 42.1, 176.7])
    assert design[0] == 0.875
    assert design[1] == 0.5


def test_pressure_vessel_known_feasible_design():
    result = PRESSURE_VESSEL.evaluate([0.875, 0.4375, 42.1, 176.7])
    assert result["feasible"]
    assert result["objective"] > 0
    assert np.all(result["constraints"] <= 1e-6)


def test_penalized_objectives_are_finite_and_not_below_raw_cost():
    for problem, x in [
        (WELDED_BEAM, [0.3, 4.0, 8.0, 0.5]),
        (PRESSURE_VESSEL, [0.5, 0.3, 40.0, 100.0]),
    ]:
        result = problem.evaluate(x)
        assert np.isfinite(result["penalized_fitness"])
        assert result["penalized_fitness"] >= result["objective"]
