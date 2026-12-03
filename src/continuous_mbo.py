
from src.mbo import MBO


class ContinuousMBO(MBO):
    """
    Continuous MBO baseline without PSO-inspired attraction.
    Keeps the same flock processing, sharing, rotation,
    evaluation budget, and step-size decay as Hybrid MBO-PSO.
    """

    def _generate_neighbor(self, bird_index):
        current_pos = self.population[bird_index]

        random_noise = (
            self.rng.normal(0, 1, self.dimensions)
            * self.step_size
            * 0.1
        )

        neighbor = current_pos + random_noise

        return self._clip_position(neighbor)

    def _clip_position(self, position):
        return position.clip(self.lower_bound, self.upper_bound)
