import numpy as np


class WOA:
    """Whale Optimization Algorithm with a strict function-evaluation budget."""

    def __init__(
        self,
        objective,
        bounds,
        dimensions,
        population_size=50,
        max_evaluations=10000,
        seed=None,
    ):
        if dimensions < 1:
            raise ValueError("dimensions must be >= 1")
        if population_size < 1:
            raise ValueError("population_size must be >= 1")
        if max_evaluations < 1:
            raise ValueError("max_evaluations must be >= 1")

        self.objective = objective
        self.dimensions = int(dimensions)
        self.population_size = int(population_size)
        self.max_evaluations = int(max_evaluations)
        self.rng = np.random.default_rng(seed)

        if np.isscalar(bounds):
            raise ValueError("bounds must be (lower_bound, upper_bound)")
        self.lower_bound = np.full(self.dimensions, bounds[0], dtype=float)
        self.upper_bound = np.full(self.dimensions, bounds[1], dtype=float)
        if np.any(self.lower_bound >= self.upper_bound):
            raise ValueError("Every lower bound must be smaller than upper bound")

        self.evaluations = 0
        self.history = []
        self.best_position = None
        self.best_fitness = np.inf

    def _evaluate(self, position):
        value = float(self.objective(np.asarray(position, dtype=float)))
        self.evaluations += 1
        if not np.isfinite(value):
            value = np.inf
        if value < self.best_fitness:
            self.best_fitness = value
            self.best_position = np.asarray(position, dtype=float).copy()
        self.history.append(self.best_fitness)
        return value

    def solve(self):
        population = self.rng.uniform(
            self.lower_bound,
            self.upper_bound,
            size=(self.population_size, self.dimensions),
        )
        fitness = np.full(self.population_size, np.inf)

        for i in range(min(self.population_size, self.max_evaluations)):
            fitness[i] = self._evaluate(population[i])

        while self.evaluations < self.max_evaluations:
            progress = self.evaluations / self.max_evaluations
            a = 2.0 - 2.0 * progress
            a2 = -1.0 - progress  # decreases linearly from -1 to -2

            for i in range(self.population_size):
                if self.evaluations >= self.max_evaluations:
                    break

                r1 = self.rng.random()
                r2 = self.rng.random()
                A = 2.0 * a * r1 - a
                C = 2.0 * r2
                p = self.rng.random()
                l = self.rng.uniform(-1.0, 1.0)

                if p < 0.5:
                    if abs(A) < 1.0:
                        # Encircling the best-known whale.
                        distance = np.abs(C * self.best_position - population[i])
                        new_position = self.best_position - A * distance
                    else:
                        # Search for prey using a randomly selected whale.
                        random_index = int(self.rng.integers(self.population_size))
                        random_whale = population[random_index]
                        distance = np.abs(C * random_whale - population[i])
                        new_position = random_whale - A * distance
                else:
                    # Spiral-shaped bubble-net attack.
                    distance = np.abs(self.best_position - population[i])
                    b = 1.0
                    new_position = (
                        distance * np.exp(b * l) * np.cos(2.0 * np.pi * l)
                        + self.best_position
                    )

                new_position = np.clip(
                    new_position, self.lower_bound, self.upper_bound
                )
                new_fitness = self._evaluate(new_position)

                if new_fitness < fitness[i]:
                    population[i] = new_position
                    fitness[i] = new_fitness

        return {
            "best_position": self.best_position.copy(),
            "best_fitness": float(self.best_fitness),
            "evaluations": self.evaluations,
            "history": self.history.copy(),
        }
