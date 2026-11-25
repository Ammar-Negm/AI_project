import os
import random
import pandas as pd

folder = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(folder, "dataset_Ai.csv"))

####################### convert strings in dataset to integers ########
def to_list(text):
    return [int(x) for x in text.strip("[] ").split()]
#######################################################################

#to find the solution of distinct row in dataset
ROW = 1
row = df.iloc[ROW]

# problem data
WEIGHTS = to_list(row["Weights"])
VALUES = to_list(row["Prices"])
CAPACITY = int(row["Capacity"])
N = len(VALUES)

# ga settings
POP_SIZE = 30
MUTATION_RATE = 0.05
GENERATIONS = 100


def fitness(sol):
    # total value of the chosen items, 0 if too heavy
    value = 0
    weight = 0
    for i in range(N):
        if sol[i] == 1:
            value += VALUES[i]
            weight += WEIGHTS[i]
    if weight > CAPACITY:
        return 0
    return value


# 1) initialization: random solutions
def init_population():
    pop = []
    for i in range(POP_SIZE):
        sol = [random.randint(0, 1) for i in range(N)]
        pop.append(sol)
    return pop


# 2) selection: take 3 random ones, the best of them is the parent
def select(pop):
    group = random.sample(pop, 3)
    return max(group, key=fitness)


# 3) crossover: first part from parent1, rest from parent2
def crossover(p1, p2):
    point = random.randint(1, N - 1)
    return p1[:point] + p2[point:]


# 4) mutation: flip a gene with small probability
def mutate(sol):
    for i in range(N):
        if random.random() < MUTATION_RATE:
            sol[i] = 1 - sol[i]
    return sol


# 5) insertion: children replace the old population, keep the best old one
def insert(pop, children):
    best_old = max(pop, key=fitness)
    children[0] = best_old
    return children


def run_ga():
    pop = init_population()

    for gen in range(GENERATIONS):          # stopping criteria: number of generations
        children = []
        for count in range(POP_SIZE):
            p1 = select(pop)
            p2 = select(pop)
            child = crossover(p1, p2)
            child = mutate(child)
            children.append(child)
        pop = insert(pop, children)

    best = max(pop, key=fitness)
    return best, GENERATIONS

if __name__ == "__main__":
    best, gens = run_ga()
    total_weight = 0
    for i in range(N):
        if best[i] == 1:
            total_weight += WEIGHTS[i]
    print("best solution:", best)
    print("value:", fitness(best))
    print("weight:", total_weight, "/", CAPACITY)