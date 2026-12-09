import random


def run_ga(weights, values, capacity, pop_size=30, mutation_rate=0.05, generations=100):
    """GA for Unbounded knapsack. Returns: best_solution, best_value, history, evals"""
    n = len(values)
    evals = 0

    def score(sol):
        value = 0
        weight = 0
        for i in range(n):
            value += sol[i] * values[i]
            weight += sol[i] * weights[i]
        if weight > capacity:
            return 0
        return value

    def fitness(sol):
        nonlocal evals
        evals += 1
        return score(sol)

    # 1) initialization: random solutions (0 to max copies that fit)
    def init_population():
        pop = []
        for _ in range(pop_size):
            sol = [0] * n
            rem = capacity
            order = list(range(n))
            random.shuffle(order)
            for j in order:
                max_c = rem // weights[j] if weights[j] > 0 else 0
                c = random.randint(0, max_c)
                sol[j] = c
                rem -= c * weights[j]
            pop.append(sol)
        return pop

    def select(pop):
        group = random.sample(pop, 3)
        return max(group, key=fitness)

    def crossover(p1, p2):
        if n < 2:
            return p1[:]
        point = random.randint(1, n - 1)
        return p1[:point] + p2[point:]

    # 4) mutation: add or remove 1 copy with small probability
    def mutate(sol):
        for i in range(n):
            if random.random() < mutation_rate:
                max_c = capacity // weights[i] if weights[i] > 0 else 0
                new_val = sol[i] + random.choice([-1, 1])
                if 0 <= new_val <= max_c:
                    sol[i] = new_val
        return sol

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
        history.append(max(score(s) for s in pop))

    best = max(pop, key=fitness)
    return best, score(best), history, evals
