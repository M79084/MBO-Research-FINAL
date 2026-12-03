"""Engineering design benchmarks for the MBO research project.

The module provides two standard constrained minimization problems:
1) Welded beam design (four continuous design variables).
2) Pressure vessel design (two thickness variables projected to 1/16-inch
   increments, plus radius and length).

Each problem exposes objective(), constraints(), evaluate(), and penalized().
All constraints use the convention g(x) <= 0.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class EngineeringProblem:
    name: str
    variable_names: tuple[str, ...]
    lower: np.ndarray
    upper: np.ndarray
    objective_function: Callable[[np.ndarray], float]
    constraint_function: Callable[[np.ndarray], np.ndarray]
    penalty_scale: np.ndarray
    penalty_factor: float = 1.0e6
    project_function: Callable[[np.ndarray], np.ndarray] | None = None

    @property
    def dimensions(self) -> int:
        return len(self.variable_names)

    def project(self, x) -> np.ndarray:
        values = np.asarray(x, dtype=float).reshape(self.dimensions)
        values = np.clip(values, self.lower, self.upper)
        if self.project_function is not None:
            values = self.project_function(values)
            values = np.clip(values, self.lower, self.upper)
        return values

    def objective(self, x) -> float:
        return float(self.objective_function(self.project(x)))

    def constraints(self, x) -> np.ndarray:
        return np.asarray(self.constraint_function(self.project(x)), dtype=float)

    def evaluate(self, x) -> dict:
        design = self.project(x)
        objective = float(self.objective_function(design))
        constraints = np.asarray(self.constraint_function(design), dtype=float)
        violations = np.maximum(constraints, 0.0)
        normalized = violations / self.penalty_scale
        max_violation = float(np.max(normalized)) if normalized.size else 0.0
        feasible = bool(np.all(constraints <= 1.0e-6))
        penalty = self.penalty_factor * float(np.sum(normalized**2))
        return {
            "design": design,
            "objective": objective,
            "constraints": constraints,
            "max_normalized_violation": max_violation,
            "feasible": feasible,
            "penalized_fitness": objective + penalty,
        }

    def penalized(self, x) -> float:
        return float(self.evaluate(x)["penalized_fitness"])


def _welded_beam_objective(x: np.ndarray) -> float:
    h, length, thickness, width = x
    return float(
        1.10471 * h**2 * length
        + 0.04811 * thickness * width * (14.0 + length)
    )


def _welded_beam_constraints(x: np.ndarray) -> np.ndarray:
    h, length, thickness, width = x
    load = 6000.0
    span = 14.0
    young = 30.0e6
    shear_modulus = 12.0e6

    moment = load * (span + length / 2.0)
    radius = np.sqrt(length**2 / 4.0 + ((h + thickness) / 2.0) ** 2)
    inertia = 2.0 * np.sqrt(2.0) * h * length * (
        length**2 / 12.0 + ((h + thickness) / 2.0) ** 2
    )

    tau_primary = moment * radius / inertia
    tau_secondary = load / (np.sqrt(2.0) * h * length)
    tau = np.sqrt(
        tau_primary**2
        + 2.0 * tau_primary * tau_secondary * length / (2.0 * radius)
        + tau_secondary**2
    )

    sigma = 6.0 * load * span / (width * thickness**2)
    delta = 4.0 * load * span**3 / (
        young * thickness**3 * width
    )
    # Classical welded-beam buckling-load expression.
    critical_load = (
        4.013
        * young
        * np.sqrt(thickness**2 * width**6 / 36.0)
        / span**2
        * (1.0 - thickness / (2.0 * span))
    )

    return np.array([
        tau - 13_600.0,
        sigma - 30_000.0,
        delta - 0.25,
        load - critical_load,
        h - width,
    ], dtype=float)


def _pressure_vessel_project(x: np.ndarray) -> np.ndarray:
    values = np.asarray(x, dtype=float).copy()
    step = 0.0625
    # Shell and head thicknesses are manufactured in multiples of 1/16 inch.
    values[0:2] = np.ceil((values[0:2] - 1.0e-12) / step) * step
    return values


def _pressure_vessel_objective(x: np.ndarray) -> float:
    shell, head, radius, length = x
    return float(
        0.6224 * shell * radius * length
        + 1.7781 * head * radius**2
        + 3.1661 * shell**2 * length
        + 19.84 * shell**2 * radius
    )


def _pressure_vessel_constraints(x: np.ndarray) -> np.ndarray:
    shell, head, radius, length = x
    required_volume = 1_296_000.0  # 750 ft^3 expressed in cubic inches
    volume = np.pi * radius**2 * length + (4.0 / 3.0) * np.pi * radius**3
    return np.array([
        0.0193 * radius - shell,
        0.00954 * radius - head,
        required_volume - volume,
        length - 240.0,
    ], dtype=float)


WELDED_BEAM = EngineeringProblem(
    name="Welded Beam",
    variable_names=("h", "l", "t", "b"),
    lower=np.array([0.1, 0.1, 0.1, 0.1], dtype=float),
    upper=np.array([2.0, 10.0, 10.0, 2.0], dtype=float),
    objective_function=_welded_beam_objective,
    constraint_function=_welded_beam_constraints,
    penalty_scale=np.array([13_600.0, 30_000.0, 0.25, 6_000.0, 2.0]),
    penalty_factor=1.0e8,
)

PRESSURE_VESSEL = EngineeringProblem(
    name="Pressure Vessel",
    variable_names=("Ts", "Th", "R", "L"),
    lower=np.array([0.0625, 0.0625, 10.0, 10.0], dtype=float),
    upper=np.array([6.1875, 6.1875, 200.0, 200.0], dtype=float),
    objective_function=_pressure_vessel_objective,
    constraint_function=_pressure_vessel_constraints,
    penalty_scale=np.array([1.0, 1.0, 10_000.0, 240.0]),
    penalty_factor=1.0e8,
    project_function=_pressure_vessel_project,
)

ENGINEERING_PROBLEMS = {
    WELDED_BEAM.name: WELDED_BEAM,
    PRESSURE_VESSEL.name: PRESSURE_VESSEL,
}
