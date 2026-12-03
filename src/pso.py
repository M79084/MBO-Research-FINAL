
import numpy as np


class PSO:

    def __init__(
        self,
        objective,
        bounds,
        dimensions,
        population_size=50,
        max_evaluations=10000,
        seed=None,
    ):
        self.objective = objective
        self.dimensions = dimensions
        self.population_size = population_size
        self.max_evaluations = max_evaluations

        self.rng = np.random.default_rng(seed)

        if np.isscalar(bounds):
            self.lower_bound = np.full(
                dimensions, -abs(bounds), dtype=float
            )
            self.upper_bound = np.full(
                dimensions, abs(bounds), dtype=float
            )
        else:
            lower, upper = bounds
            self.lower_bound = np.broadcast_to(
                np.asarray(lower, dtype=float), (dimensions,)
            ).copy()
            self.upper_bound = np.broadcast_to(
                np.asarray(upper, dtype=float), (dimensions,)
            ).copy()

        self.velocity_limit = 0.2 * (
            self.upper_bound - self.lower_bound
        )

        self.w = 0.7298
        self.c1 = 1.49618
        self.c2 = 1.49618

        self.evaluations = 0
        self.history = []

        self.positions = None
        self.velocities = None
        self.pbest_positions = None
        self.pbest_fitness = None

        self.gbest_position = None
        self.gbest_fitness = float("inf")

    def _evaluate(self, position):
        if self.evaluations >= self.max_evaluations:
            return None

        fitness = float(self.objective(position))
        self.evaluations += 1

        return fitness

    def _initialize(self):
        self.positions = self.rng.uniform(
            self.lower_bound,
            self.upper_bound,
            size=(self.population_size, self.dimensions),
        )

        self.velocities = self.rng.uniform(
            -self.velocity_limit,
            self.velocity_limit,
            size=(self.population_size, self.dimensions),
        )

        self.pbest_positions = self.positions.copy()
        self.pbest_fitness = np.full(
            self.population_size, float("inf")
        )

        for i in range(self.population_size):
            fitness = self._evaluate(self.positions[i])

            self.pbest_fitness[i] = fitness

            if fitness < self.gbest_fitness:
                self.gbest_fitness = fitness
                self.gbest_position = self.positions[i].copy()

    def solve(self):
        self._initialize()

        while self.evaluations < self.max_evaluations:

            for i in range(self.population_size):

                if self.evaluations >= self.max_evaluations:
                    break

                r1 = self.rng.random(self.dimensions)
                r2 = self.rng.random(self.dimensions)

                cognitive = (
                    self.c1
                    * r1
                    * (self.pbest_positions[i] - self.positions[i])
                )

                social = (
                    self.c2
                    * r2
                    * (self.gbest_position - self.positions[i])
                )

                self.velocities[i] = (
                    self.w * self.velocities[i]
                    + cognitive
                    + social
                )

                self.velocities[i] = np.clip(
                    self.velocities[i],
                    -self.velocity_limit,
                    self.velocity_limit,
                )

                self.positions[i] += self.velocities[i]

                self.positions[i] = np.clip(
                    self.positions[i],
                    self.lower_bound,
                    self.upper_bound,
                )

                fitness = self._evaluate(self.positions[i])

                if fitness < self.pbest_fitness[i]:
                    self.pbest_fitness[i] = fitness
                    self.pbest_positions[i] = self.positions[i].copy()

                if fitness < self.gbest_fitness:
                    self.gbest_fitness = fitness
                    self.gbest_position = self.positions[i].copy()

            self.history.append(self.gbest_fitness)

        return {
            "best_position": self.gbest_position.copy(),
            "best_fitness": self.gbest_fitness,
            "evaluations": self.evaluations,
            "history": self.history.copy(),
        }
