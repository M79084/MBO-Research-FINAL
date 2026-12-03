import numpy as np


class GWO:
    """Grey Wolf Optimizer with a strict function-evaluation budget."""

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
        if population_size < 3:
            raise ValueError("GWO requires population_size >= 3")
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
        self.alpha_position = None
        self.beta_position = None
        self.delta_position = None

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

        # Initial population evaluation (also supports budgets smaller than N).
        for i in range(min(self.population_size, self.max_evaluations)):
            fitness[i] = self._evaluate(population[i])

        while self.evaluations < self.max_evaluations:
            order = np.argsort(fitness)
            alpha = population[order[0]].copy()
            beta = population[order[1]].copy()
            delta = population[order[2]].copy()
            self.alpha_position = alpha.copy()
            self.beta_position = beta.copy()
            self.delta_position = delta.copy()

            progress = self.evaluations / self.max_evaluations
            a = 2.0 - 2.0 * progress

            for i in range(self.population_size):
                if self.evaluations >= self.max_evaluations:
                    break

                candidates = []
                for leader in (alpha, beta, delta):
                    r1 = self.rng.random(self.dimensions)
                    r2 = self.rng.random(self.dimensions)
                    A = 2.0 * a * r1 - a
                    C = 2.0 * r2
                    D = np.abs(C * leader - population[i])
                    candidates.append(leader - A * D)

                new_position = np.mean(candidates, axis=0)
                new_position = np.clip(
                    new_position, self.lower_bound, self.upper_bound
                )
                new_fitness = self._evaluate(new_position)

                if new_fitness < fitness[i]:
                    population[i] = new_position
                    fitness[i] = new_fitness

            # Re-evaluate the leader ranking from the current population.
            # Global best is tracked independently in _evaluate.

        return {
            "best_position": self.best_position.copy(),
            "best_fitness": float(self.best_fitness),
            "evaluations": self.evaluations,
            "history": self.history.copy(),
        }
