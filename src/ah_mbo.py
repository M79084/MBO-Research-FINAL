
import numpy as np

from src.mbo import MBO


class AH_MBO(MBO):
    """
    Adaptive Hybrid Migrating Birds Optimization.

    Extends the current Hybrid MBO-PSO implementation
    with evaluation-based adaptive learning coefficients
    and adaptive random perturbation.
    """

    def __init__(
        self,
        objective,
        bounds,
        dimensions,
        population_size=21,
        neighbors_count=3,
        shared_neighbors=1,
        tours=10,
        max_evaluations=10000,
        seed=None,
    ):
        super().__init__(
            objective=objective,
            bounds=bounds,
            dimensions=dimensions,
            population_size=population_size,
            neighbors_count=neighbors_count,
            shared_neighbors=shared_neighbors,
            tours=tours,
            max_evaluations=max_evaluations,
            seed=seed,
        )

    def _generate_neighbor(self, bird_index):

        current_pos = self.population[bird_index]
        pbest = self.pbest_positions[bird_index]
        gbest = self.best_position

        # Normalized optimization progress
        progress = min(
            1.0,
            self.evaluations / self.max_evaluations
        )

        # Adaptive learning coefficients
        c1 = 2.0 - 0.5 * progress
        c2 = 0.5 + 1.5 * progress

        # Adaptive random perturbation
        noise_scale = 0.02 + 0.18 * (1.0 - progress)

        # Random vectors
        r1 = self.rng.uniform(0, 1, self.dimensions)
        r2 = self.rng.uniform(0, 1, self.dimensions)

        # Attraction components
        personal_attraction = (
            c1 * r1 * (pbest - current_pos)
        )

        global_attraction = (
            c2 * r2 * (gbest - current_pos)
        )

        # Adaptive exploration component
        random_noise = (
            self.rng.normal(0, 1, self.dimensions)
            * self.step_size
            * noise_scale
        )

        # Generate new neighbor
        neighbor = (
            current_pos
            + personal_attraction
            + global_attraction
            + random_noise
        )

        return np.clip(
            neighbor,
            self.lower_bound,
            self.upper_bound
        )
