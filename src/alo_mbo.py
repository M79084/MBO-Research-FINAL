
import math
import numpy as np


class ALOMBO:

    def __init__(
        self,
        objective,
        lower_bound,
        upper_bound,
        dimensions,
        population_size=21,
        neighbors_count=3,
        shared_neighbors=1,
        tours=10,
        max_evaluations=10000,
        stagnation_limit=10,
        levy_beta=1.5,
        levy_probability_min=0.05,
        levy_probability_max=0.5,
        step_min=0.001,
        step_max=0.01,
        gamma=1.0,
        seed=None,
    ):

        if dimensions < 1:
            raise ValueError("dimensions must be positive.")

        if population_size < 3:
            raise ValueError("population_size must be at least 3.")

        if neighbors_count < 1:
            raise ValueError("neighbors_count must be positive.")

        if not 0 <= shared_neighbors < neighbors_count:
            raise ValueError("Invalid shared_neighbors value.")

        if tours < 1:
            raise ValueError("tours must be positive.")

        if max_evaluations < population_size:
            raise ValueError("Evaluation budget is too small.")

        if stagnation_limit < 1:
            raise ValueError("stagnation_limit must be positive.")

        if not 0 < levy_beta < 2:
            raise ValueError("levy_beta must be between 0 and 2.")

        if not 0 <= levy_probability_min <= levy_probability_max <= 1:
            raise ValueError("Invalid Levy probability range.")

        if step_min < 0 or step_max < step_min:
            raise ValueError("Invalid step-size range.")

        if gamma <= 0:
            raise ValueError("gamma must be positive.")

        self.objective = objective
        self.dimensions = dimensions

        self.population_size = population_size
        self.neighbors_count = neighbors_count
        self.shared_neighbors = shared_neighbors
        self.tours = tours

        self.max_evaluations = max_evaluations
        self.stagnation_limit = stagnation_limit

        self.levy_beta = levy_beta
        self.levy_probability_min = levy_probability_min
        self.levy_probability_max = levy_probability_max

        self.step_min = step_min
        self.step_max = step_max
        self.gamma = gamma

        self.rng = np.random.default_rng(seed)

        self.lower_bound = np.broadcast_to(
            np.asarray(lower_bound, dtype=float),
            (dimensions,),
        ).copy()

        self.upper_bound = np.broadcast_to(
            np.asarray(upper_bound, dtype=float),
            (dimensions,),
        ).copy()

        if np.any(self.lower_bound >= self.upper_bound):
            raise ValueError(
                "Every lower bound must be smaller than upper bound."
            )

        self.search_range = (
            self.upper_bound - self.lower_bound
        )

        self.evaluations = 0
        self.history = []

        self.best_position = None
        self.best_fitness = float("inf")

        self.population = None
        self.fitness = None
        self.stagnation = None

        self._calculate_levy_scale()

    # --------------------------------------------------
    # LEVY FLIGHT
    # --------------------------------------------------

    def _calculate_levy_scale(self):

        beta = self.levy_beta

        numerator = (
            math.gamma(1 + beta)
            * math.sin(math.pi * beta / 2)
        )

        denominator = (
            math.gamma((1 + beta) / 2)
            * beta
            * 2 ** ((beta - 1) / 2)
        )

        self.levy_sigma = (
            numerator / denominator
        ) ** (1 / beta)

    def _levy_vector(self):

        u = self.rng.normal(
            0,
            self.levy_sigma,
            self.dimensions,
        )

        v = self.rng.normal(
            0,
            1,
            self.dimensions,
        )

        return u / np.maximum(
            np.abs(v) ** (1 / self.levy_beta),
            1e-12,
        )

    def _levy_move(self, position, step_size):

        candidate = (
            position
            + step_size
            * self._levy_vector()
            * self.search_range
        )

        return self._clip(candidate)

    # --------------------------------------------------
    # LOCAL SEARCH
    # --------------------------------------------------

    def _local_move(self, position):

        perturbation = self.rng.uniform(
            -0.01,
            0.01,
            self.dimensions,
        ) * self.search_range

        return self._clip(
            position + perturbation
        )

    # --------------------------------------------------
    # CANDIDATE GENERATION
    # --------------------------------------------------

    def _create_candidate(
        self,
        position,
        levy_probability,
        step_size,
    ):

        if self.rng.random() < levy_probability:

            return self._levy_move(
                position,
                step_size,
            )

        return self._local_move(position)

    # --------------------------------------------------
    # BOUNDARY CONTROL
    # --------------------------------------------------

    def _clip(self, position):

        return np.clip(
            position,
            self.lower_bound,
            self.upper_bound,
        )

    # --------------------------------------------------
    # FITNESS EVALUATION
    # --------------------------------------------------

    def _evaluate(self, position):

        if self.evaluations >= self.max_evaluations:
            return float("inf")

        self.evaluations += 1

        value = float(
            self.objective(
                np.asarray(position, dtype=float)
            )
        )

        if not np.isfinite(value):
            return float("inf")

        return value

    # --------------------------------------------------
    # POPULATION INITIALIZATION
    # --------------------------------------------------

    def _initialize(self):

        self.population = self.rng.uniform(
            self.lower_bound,
            self.upper_bound,
            size=(
                self.population_size,
                self.dimensions,
            ),
        )

        self.fitness = np.full(
            self.population_size,
            float("inf"),
        )

        self.stagnation = np.zeros(
            self.population_size,
            dtype=int,
        )

        for i in range(self.population_size):

            self.fitness[i] = self._evaluate(
                self.population[i]
            )

        self._update_global_best()

        self.history.append(
            self.best_fitness
        )

    # --------------------------------------------------
    # GLOBAL BEST UPDATE
    # --------------------------------------------------

    def _update_global_best(self):

        index = int(np.argmin(self.fitness))

        if self.fitness[index] < self.best_fitness:

            self.best_fitness = float(
                self.fitness[index]
            )

            self.best_position = (
                self.population[index].copy()
            )

            return True

        return False

    # --------------------------------------------------
    # ADAPTIVE PARAMETERS
    # --------------------------------------------------

    def _adaptive_parameters(self, global_stagnation):

        progress = min(
            1.0,
            self.evaluations / self.max_evaluations,
        )

        step_size = (
            self.step_min
            + (self.step_max - self.step_min)
            * (1 - progress) ** self.gamma
        )

        stagnation_ratio = min(
            1.0,
            global_stagnation / self.stagnation_limit,
        )

        levy_probability = (
            self.levy_probability_min
            + (
                self.levy_probability_max
                - self.levy_probability_min
            )
            * stagnation_ratio
        )

        return step_size, levy_probability

    # --------------------------------------------------
    # BIRD MOVEMENT AND NEIGHBOR SHARING
    # --------------------------------------------------

    def _process_bird(
        self,
        bird_index,
        incoming_neighbors,
        levy_probability,
        step_size,
    ):

        current_position = self.population[bird_index].copy()
        current_fitness = self.fitness[bird_index]

        # Keep already evaluated shared neighbors.
        candidates = list(incoming_neighbors)

        # Generate new neighbors.
        new_neighbor_count = (
            self.neighbors_count - len(incoming_neighbors)
        )

        for _ in range(new_neighbor_count):

            if self.evaluations >= self.max_evaluations:
                break

            candidate = self._create_candidate(
                current_position,
                levy_probability,
                step_size,
            )

            candidate_fitness = self._evaluate(candidate)

            candidates.append(
                (candidate, candidate_fitness)
            )

        # Find the best candidate.
        best_position = current_position
        best_fitness = current_fitness
        selected_index = None

        for index, (candidate, candidate_fitness) in enumerate(candidates):

            if candidate_fitness < best_fitness:

                best_position = candidate
                best_fitness = candidate_fitness
                selected_index = index

        # Update bird position.
        if best_fitness < current_fitness:

            self.population[bird_index] = best_position.copy()
            self.fitness[bird_index] = best_fitness
            self.stagnation[bird_index] = 0

        else:

            self.stagnation[bird_index] += 1

        # Select the best unselected neighbors for sharing.
        if self.shared_neighbors == 0:
            return []

        sorted_indices = sorted(
            range(len(candidates)),
            key=lambda index: candidates[index][1],
        )

        outgoing_neighbors = []

        for index in sorted_indices:

            if index == selected_index:
                continue

            candidate, candidate_fitness = candidates[index]

            outgoing_neighbors.append(
                (candidate.copy(), candidate_fitness)
            )

            if len(outgoing_neighbors) >= self.shared_neighbors:
                break

        return outgoing_neighbors

    # --------------------------------------------------
    # OPPOSITION-BASED LEARNING
    # --------------------------------------------------

    def _opposition_learning(self):

        if self.evaluations >= self.max_evaluations:
            return

        for i in range(self.population_size):

            if self.evaluations >= self.max_evaluations:
                break

            if self.stagnation[i] < self.stagnation_limit:
                continue

            opposition = (
                self.lower_bound
                + self.upper_bound
                - self.population[i]
            )

            opposition = self._clip(opposition)

            opposition_fitness = self._evaluate(opposition)

            if opposition_fitness < self.fitness[i]:

                self.population[i] = opposition
                self.fitness[i] = opposition_fitness

            self.stagnation[i] = 0

    # --------------------------------------------------
    # FLOCK ROTATION
    # --------------------------------------------------

    def _rotate_flock(self):

        self.population = np.roll(
            self.population,
            -1,
            axis=0,
        )

        self.fitness = np.roll(
            self.fitness,
            -1,
        )

        self.stagnation = np.roll(
            self.stagnation,
            -1,
        )

    # --------------------------------------------------
    # MAIN OPTIMIZATION LOOP
    # --------------------------------------------------

    def solve(self):

        self._initialize()

        global_stagnation = 0

        while self.evaluations < self.max_evaluations:

            # Perform the configured number of tours
            # before rotating the flock leader.
            for _ in range(self.tours):

                if self.evaluations >= self.max_evaluations:
                    break

                step_size, levy_probability = (
                    self._adaptive_parameters(
                        global_stagnation
                    )
                )

                improved_during_tour = False

                incoming_neighbors = []

                # Process birds from leader to tail.
                for bird_index in range(self.population_size):

                    if self.evaluations >= self.max_evaluations:
                        break

                    outgoing_neighbors = self._process_bird(
                        bird_index,
                        incoming_neighbors,
                        levy_probability,
                        step_size,
                    )

                    incoming_neighbors = outgoing_neighbors

                # Apply Opposition-Based Learning.
                self._opposition_learning()

                # Update global best.
                if self._update_global_best():
                    improved_during_tour = True

                # Update global stagnation.
                if improved_during_tour:
                    global_stagnation = 0
                else:
                    global_stagnation += 1

                # Record convergence history.
                self.history.append(
                    self.best_fitness
                )

            # Rotate the flock after the configured tours.
            self._rotate_flock()

        return {
            "best_position": self.best_position.copy(),
            "best_fitness": float(self.best_fitness),
            "evaluations": self.evaluations,
            "history": np.asarray(
                self.history,
                dtype=float,
            ),
        }
