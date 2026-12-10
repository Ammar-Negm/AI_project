"""
0-1 knapsack: Genetic Algorithm (GA), Memetic Algorithm (MA) and exact DP.
Ported from MA___GA_bounded_solution.ipynb (same logic and same default parameters),
but every function takes the problem as arguments so the GUI can call it on any instance.
"""
import random
import time

POP_SIZE = 30
MUTATION_RATE = 0.05
GENERATIONS = 100


class Knapsack01:
    def __init__(self, weights, values, capacity,
                 pop_size=POP_SIZE, mutation_rate=MUTATION_RATE, generations=GENERATIONS):
        self.w = weights
        self.v = values
        self.cap = capacity
        self.n = len(values)
        self.pop_size = pop_size
        self.mutation_rate = mutation_rate
        self.generations = generations

    # ---------------- basic functions ----------------
    def total_weight(self, sol):
        return sum(w for s, w in zip(sol, self.w) if s == 1)

    def total_value(self, sol):
        return sum(v for s, v in zip(sol, self.v) if s == 1)

    def fitness(self, sol):
        # total value of the chosen items, 0 if the knapsack is too heavy
        wt = 0
        val = 0
        for s, w, v in zip(sol, self.w, self.v):
            if s == 1:
                wt += w
                val += v
        return 0 if wt > self.cap else val

    # ---------------- GA operators ----------------
    def init_population(self):
        return [[random.randint(0, 1) for _ in range(self.n)] for _ in range(self.pop_size)]

    def select(self, population):
        tournament = random.sample(population, 3)          # tournament of 3
        return max(tournament, key=self.fitness)

    def crossover(self, p1, p2):
        if self.n < 2:
            return p1[:]
        point = random.randint(1, self.n - 1)              # one-point crossover
        return p1[:point] + p2[point:]

    def mutate(self, sol):
        sol = sol.copy()
        for i in range(self.n):
            if random.random() < self.mutation_rate:       # bit flip
                sol[i] = 1 - sol[i]
        return sol

    def insert(self, population, children):
        best_old = max(population, key=self.fitness)       # elitism
        children[0] = best_old.copy()
        return children

    # ---------------- MA extras ----------------
    def repair(self, sol):
        """Remove the item with the worst value/weight ratio until the solution fits."""
        sol = sol.copy()
        current_weight = self.total_weight(sol)
        while current_weight > self.cap:
            chosen = [i for i in range(self.n) if sol[i] == 1]
            worst = min(chosen, key=lambda i: self.v[i] / self.w[i])
            sol[worst] = 0
            current_weight -= self.w[worst]
        return sol

    def local_search(self, sol):
        """Best-improvement hill climbing: flip the single bit that improves fitness most, repeat."""
        best = sol.copy()
        cur_w = self.total_weight(best)
        cur_v = self.total_value(best)
        cur_fit = cur_v if cur_w <= self.cap else 0
        while True:
            best_fit = cur_fit
            best_i = None
            for i in range(self.n):
                if best[i] == 1:
                    nw, nv = cur_w - self.w[i], cur_v - self.v[i]
                else:
                    nw, nv = cur_w + self.w[i], cur_v + self.v[i]
                f = nv if nw <= self.cap else 0
                if f > best_fit:
                    best_fit = f
                    best_i = i
            if best_i is None:
                break
            if best[best_i] == 1:
                cur_w -= self.w[best_i]
                cur_v -= self.v[best_i]
            else:
                cur_w += self.w[best_i]
                cur_v += self.v[best_i]
            best[best_i] = 1 - best[best_i]
            cur_fit = best_fit
        return best

    # ---------------- main loops ----------------
    def _run(self, memetic):
        start = time.perf_counter()
        population = self.init_population()
        if memetic:
            population = [self.repair(s) for s in population]
        history = [max(self.fitness(s) for s in population)]
        for _ in range(self.generations):
            children = []
            for _ in range(self.pop_size):
                p1 = self.select(population)
                p2 = self.select(population)
                child = self.crossover(p1, p2)
                child = self.mutate(child)
                if memetic:
                    child = self.repair(child)
                    child = self.local_search(child)
                children.append(child)
            population = self.insert(population, children)
            history.append(max(self.fitness(s) for s in population))
        best = max(population, key=self.fitness)
        return {
            "solution": best,
            "value": self.fitness(best),
            "weight": self.total_weight(best),
            "time": time.perf_counter() - start,
            "history": history,
        }


def run_ga(weights, values, capacity, seed=None):
    if seed is not None:
        random.seed(seed)
    return Knapsack01(weights, values, capacity)._run(memetic=False)


def run_ma(weights, values, capacity, seed=None):
    if seed is not None:
        random.seed(seed)
    return Knapsack01(weights, values, capacity)._run(memetic=True)


def dp_optimum(weights, values, capacity):
    """Exact optimum by dynamic programming. Returns (value, seconds)."""
    start = time.perf_counter()
    dp = [0] * (capacity + 1)
    for w, v in zip(weights, values):
        for c in range(capacity, w - 1, -1):
            if dp[c - w] + v > dp[c]:
                dp[c] = dp[c - w] + v
    return dp[capacity], time.perf_counter() - start
