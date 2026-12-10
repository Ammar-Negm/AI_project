"""
Unbounded knapsack: Genetic Algorithm (GA), Memetic Algorithm (MA) and exact DP.
Ported from MA___GA_unbounded_solution.ipynb (same logic and same default parameters),
but every function takes the problem as arguments so the GUI can call it on any instance.
"""
import random
import time

POPULATION_SIZE = 40
GENERATIONS = 150
MUTATION_CHANCE = 0.1


class KnapsackUnbounded:
    def __init__(self, weights, prices, capacity,
                 population_size=POPULATION_SIZE, generations=GENERATIONS,
                 mutation_chance=MUTATION_CHANCE):
        self.w = weights
        self.p = prices
        self.cap = capacity
        self.n = len(prices)
        self.population_size = population_size
        self.generations = generations
        self.mutation_chance = mutation_chance
        # 3 orderings used by the "remove one copy and refill" move of the local search
        n = self.n
        self.refill_orders = (
            sorted(range(n), key=lambda i: prices[i] / weights[i], reverse=True),
            sorted(range(n), key=lambda i: prices[i], reverse=True),
            sorted(range(n), key=lambda i: weights[i]),
        )

    # ---------------- basic functions ----------------
    def total_weight(self, sol):
        return sum(s * w for s, w in zip(sol, self.w))

    def total_price(self, sol):
        return sum(s * p for s, p in zip(sol, self.p))

    def fitness(self, sol):
        # total price, -1 if the knapsack is too heavy
        if self.total_weight(sol) > self.cap:
            return -1
        return self.total_price(sol)

    # ---------------- GA operators ----------------
    def random_solution(self):
        sol = [0] * self.n
        weight = 0
        for _ in range(50):                                 # 50 attempts to add a copy
            i = random.randint(0, self.n - 1)
            if weight + self.w[i] <= self.cap:
                sol[i] += 1
                weight += self.w[i]
        return sol

    def rank_parents(self, pop):
        ranked = sorted(pop, key=self.fitness, reverse=True)
        return ranked[:len(pop) // 2]                       # better half

    def selection(self, better_half):
        return random.choice(better_half), random.choice(better_half)

    def crossover(self, p1, p2):                            # uniform crossover
        return [p1[i] if random.random() < 0.5 else p2[i] for i in range(self.n)]

    def mutate(self, sol):
        if random.random() < self.mutation_chance:
            i = random.randint(0, self.n - 1)
            sol[i] = sol[i] + random.choice([-1, 1])
            if sol[i] < 0:
                sol[i] = 0
        return sol

    def fix_weight(self, sol):
        weight = self.total_weight(sol)
        while weight > self.cap:
            i = random.randint(0, self.n - 1)
            if sol[i] > 0:
                sol[i] -= 1
                weight -= self.w[i]
        return sol

    # ---------------- MA local search ----------------
    def hill_climbing(self, solution):
        cur = solution.copy()
        cur_w = self.total_weight(cur)
        cur_p = self.total_price(cur)
        W, P, C, n = self.w, self.p, self.cap, self.n
        while True:
            best_fit = cur_p
            best_move = None
            # 1) add one copy of item i
            for i in range(n):
                if cur_w + W[i] <= C and cur_p + P[i] > best_fit:
                    best_fit = cur_p + P[i]
                    best_move = ("add", i)
            # 2) replace one copy of item i by one copy of item j
            for i in range(n):
                if cur[i] == 0:
                    continue
                for j in range(n):
                    if i == j:
                        continue
                    if cur_w - W[i] + W[j] <= C and cur_p - P[i] + P[j] > best_fit:
                        best_fit = cur_p - P[i] + P[j]
                        best_move = ("replace", i, j)
            # 3) remove one copy of item i, then greedily refill (3 orderings)
            for i in range(n):
                if cur[i] == 0:
                    continue
                for order in self.refill_orders:
                    new = cur.copy()
                    new[i] -= 1
                    remaining = C - (cur_w - W[i])
                    f = cur_p - P[i]
                    for j in order:
                        copies = remaining // W[j]
                        if copies > 0:
                            new[j] += copies
                            remaining -= copies * W[j]
                            f += copies * P[j]
                    if f > best_fit and new != cur:
                        best_fit = f
                        best_move = ("refill", new)
            if best_move is None:
                break
            if best_move[0] == "add":
                cur[best_move[1]] += 1
                cur_w += W[best_move[1]]
            elif best_move[0] == "replace":
                _, i, j = best_move
                cur[i] -= 1
                cur[j] += 1
                cur_w += W[j] - W[i]
            else:
                cur = best_move[1]
                cur_w = self.total_weight(cur)
            cur_p = best_fit
        return cur

    # ---------------- main loop ----------------
    def _run(self, initial_population, memetic):
        start = time.perf_counter()
        population = [s.copy() for s in initial_population]
        if memetic:
            population = [self.hill_climbing(s.copy()) for s in population]
        best = max(population, key=self.fitness).copy()
        best_fit = self.fitness(best)
        history = [best_fit]
        for _ in range(self.generations):
            better_half = self.rank_parents(population)
            new_population = []
            for _ in range(self.population_size):
                p1, p2 = self.selection(better_half)
                child = self.crossover(p1, p2)
                child = self.mutate(child)
                child = self.fix_weight(child)
                if memetic:
                    child = self.hill_climbing(child)
                new_population.append(child)
            new_population[0] = max(population, key=self.fitness).copy()   # elitism
            population = new_population
            gen_best = max(population, key=self.fitness)
            if self.fitness(gen_best) > best_fit:
                best = gen_best.copy()
                best_fit = self.fitness(best)
            history.append(best_fit)
        return {
            "solution": best,
            "value": best_fit,
            "weight": self.total_weight(best),
            "time": time.perf_counter() - start,
            "history": history,
        }


def _run(weights, prices, capacity, seed, memetic):
    problem = KnapsackUnbounded(weights, prices, capacity)
    if seed is not None:
        random.seed(seed)                      # same seed -> GA and MA start from the same population
    initial = [problem.random_solution() for _ in range(problem.population_size)]
    if seed is not None:
        random.seed(seed + 10000)
    return problem._run(initial, memetic)


def run_ga(weights, prices, capacity, seed=None):
    return _run(weights, prices, capacity, seed, memetic=False)


def run_ma(weights, prices, capacity, seed=None):
    return _run(weights, prices, capacity, seed, memetic=True)


def dp_optimum(weights, prices, capacity):
    """Exact optimum by dynamic programming. Returns (value, seconds)."""
    start = time.perf_counter()
    dp = [0] * (capacity + 1)
    for c in range(1, capacity + 1):
        for w, p in zip(weights, prices):
            if w <= c and dp[c - w] + p > dp[c]:
                dp[c] = dp[c - w] + p
    return dp[capacity], time.perf_counter() - start
