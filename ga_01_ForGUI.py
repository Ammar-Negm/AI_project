import random


def run_ga(weights, values, capacity, pop_size=30, mutation_rate=0.05, generations=100):
    """GA for 0-1 knapsack. Returns: best_solution, best_value, history, evals"""
    n = len(values)
    evals = 0                      # counts how many times fitness is called

    def score(sol):
        # total value of chosen items, 0 if too heavy (does NOT count evals)
        value = 0
        weight = 0
        for i in range(n):
            if sol[i] == 1:
                value += values[i]
                weight += weights[i]
        if weight > capacity:
            return 0
        return value

    def fitness(sol):
        nonlocal evals
        evals += 1
        return score(sol)

    # 1) initialization: random solutions
    def init_population():
        return [[random.randint(0, 1) for _ in range(n)] for _ in range(pop_size)]

    # 2) selection: take 3 random ones, the best of them is the parent
    def select(pop):
        group = random.sample(pop, 3)
        return max(group, key=fitness)

    # 3) crossover: first part from parent1, rest from parent2
    def crossover(p1, p2):
        if n < 2:
            return p1[:]
        point = random.randint(1, n - 1)
        return p1[:point] + p2[point:]

    # 4) mutation: flip a gene with small probability
    def mutate(sol):
        for i in range(n):
            if random.random() < mutation_rate:
                sol[i] = 1 - sol[i]
        return sol

    # 5) insertion: children replace the old population, keep the best old one
    def insert(pop, children):
        best_old = max(pop, key=fitness)
        children[0] = best_old[:]
        return children

    pop = init_population()
    history = []
    for gen in range(generations):
        children = []
        for _ in range(pop_size):
            p1 = select(pop)
            p2 = select(pop)
            child = crossover(p1, p2)
            child = mutate(child)
            children.append(child)
        pop = insert(pop, children)
        history.append(max(score(s) for s in pop))   # best value of this generation

    best = max(pop, key=fitness)
    return best, score(best), history, evals
