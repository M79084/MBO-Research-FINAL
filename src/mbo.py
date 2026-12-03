import numpy as np


class MBO:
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
        self.objective = objective
        self.dimensions = dimensions
        self.population_size = population_size
        self.neighbors_count = neighbors_count
        self.shared_neighbors = shared_neighbors
        self.tours = tours
        self.max_evaluations = max_evaluations

        self.rng = np.random.default_rng(seed)

        if np.isscalar(bounds):
            self.lower_bound = np.full(dimensions, -abs(bounds), dtype=float)
            self.upper_bound = np.full(dimensions, abs(bounds), dtype=float)
        else:
            lower, upper = bounds
            self.lower_bound = np.broadcast_to(np.asarray(lower, dtype=float), (dimensions,)).copy()
            self.upper_bound = np.broadcast_to(np.asarray(upper, dtype=float), (dimensions,)).copy()

        self.step_size = 0.05 * (self.upper_bound - self.lower_bound)

        self.evaluations = 0
        self.history = []
        self.population = []
        self.fitness = []
        self.best_position = None
        self.best_fitness = float("inf")
        
        # برای ذخیره بهترین جواب شخصی هر پرنده (Personal Best)
        self.pbest_positions = []
        self.pbest_fitness = []

    def _evaluate(self, position):
        if self.evaluations >= self.max_evaluations:
            return None
        fitness = float(self.objective(position))
        self.evaluations += 1
        return fitness

    def _initialize_population(self):
        for _ in range(self.population_size):
            position = self.rng.uniform(self.lower_bound, self.upper_bound)
            fitness = self._evaluate(position)
            self.population.append(position)
            self.fitness.append(fitness)
            self.pbest_positions.append(position.copy())
            self.pbest_fitness.append(fitness)
            
            if fitness < self.best_fitness:
                self.best_fitness = fitness
                self.best_position = position.copy()

    def _generate_neighbor(self, bird_index):
        current_pos = self.population[bird_index]
        pbest = self.pbest_positions[bird_index]
        
        # حرکت به سمت بهترین جواب شخصی (pbest) و بهترین جواب کل (gbest)
        r1 = self.rng.uniform(0, 1, self.dimensions)
        r2 = self.rng.uniform(0, 1, self.dimensions)
        
        # ضرایب یادگیری
        c1 = 1.5
        c2 = 1.5
        
        attraction_to_pbest = c1 * r1 * (pbest - current_pos)
        attraction_to_gbest = c2 * r2 * (self.best_position - current_pos)
        
        # گام تصادفی کوچک برای تنوع
        random_noise = self.rng.normal(0, 1, self.dimensions) * self.step_size * 0.1
        
        neighbor = current_pos + attraction_to_pbest + attraction_to_gbest + random_noise
        
        return np.clip(neighbor, self.lower_bound, self.upper_bound)

    def _process_bird(self, bird_index, incoming_neighbors):
        current_position = self.population[bird_index]
        current_fitness = self.fitness[bird_index]

        candidates = list(incoming_neighbors)
        new_neighbors_count = self.neighbors_count - len(candidates)

        for _ in range(new_neighbors_count):
            if self.evaluations >= self.max_evaluations:
                break
            position = self._generate_neighbor(bird_index)
            fitness = self._evaluate(position)
            candidates.append((position, fitness))

        if not candidates:
            return []

        candidates.sort(key=lambda item: item[1])
        best_position, best_fitness = candidates[0]
        selected_index = None

        if best_fitness < current_fitness:
            self.population[bird_index] = best_position.copy()
            self.fitness[bird_index] = best_fitness
            selected_index = 0
            current_position = best_position
            current_fitness = best_fitness

        # به‌روزرسانی بهترین جواب شخصی (pbest)
        if current_fitness < self.pbest_fitness[bird_index]:
            self.pbest_fitness[bird_index] = current_fitness
            self.pbest_positions[bird_index] = current_position.copy()

        # به‌روزرسانی بهترین جواب کل (gbest)
        if current_fitness < self.best_fitness:
            self.best_fitness = current_fitness
            self.best_position = current_position.copy()

        unused_neighbors = [
            candidate for index, candidate in enumerate(candidates)
            if index != selected_index
        ]
        unused_neighbors.sort(key=lambda item: item[1])
        shared = unused_neighbors[:self.shared_neighbors]

        return [(position.copy(), fitness) for position, fitness in shared]

    def _rotate_flock(self):
        self.population = self.population[1:] + self.population[:1]
        self.fitness = self.fitness[1:] + self.fitness[:1]
        self.pbest_positions = self.pbest_positions[1:] + self.pbest_positions[:1]
        self.pbest_fitness = self.pbest_fitness[1:] + self.pbest_fitness[:1]

    def solve(self):
        self._initialize_population()
        completed_tours = 0

        while self.evaluations < self.max_evaluations:
            incoming_neighbors = []

            for bird_index in range(self.population_size):
                if self.evaluations >= self.max_evaluations:
                    break
                incoming_neighbors = self._process_bird(bird_index, incoming_neighbors)

            completed_tours += 1
            self.history.append(self.best_fitness)

            if completed_tours >= self.tours:
                self._rotate_flock()
                completed_tours = 0
                
                # کاهش تدریجی گام حرکت (برای دقت بیشتر در انتها)
                self.step_size *= 0.95

        return {
            "best_position": self.best_position.copy(),
            "best_fitness": self.best_fitness,
            "evaluations": self.evaluations,
            "history": self.history.copy(),
        }