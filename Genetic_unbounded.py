import os
import random
import pandas as pd

# read the problem from the csv file that sits next to this script
def read_problem(row_number):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset_Ai.csv")
    table = pd.read_csv(path)
    line = table.iloc[row_number]
    weights = [int(x) for x in line["Weights"].strip("[] ").split()]
    prices = [int(x) for x in line["Prices"].strip("[] ").split()]
    capacity = int(line["Capacity"])
    return weights, prices, capacity


ROW_NUMBER = 1
item_weights, item_prices, max_weight = read_problem(ROW_NUMBER)
n_items = len(item_weights)

# ga settings
population_size = 40
generations = 150
mutation_chance = 0.1


# total weight of a solution
def total_weight(sol):
    w = 0
    for i in range(n_items):
        w = w + sol[i] * item_weights[i]
    return w


# total price of a solution, -1 if it does not fit in the bag
def total_price(sol):
    if total_weight(sol) > max_weight:
        return -1
    p = 0
    for i in range(n_items):
        p = p + sol[i] * item_prices[i]
    return p


# one random solution: try to add copies of random items while they fit
def random_solution():
    sol = [0] * n_items
    for tries in range(50):
        i = random.randint(0, n_items - 1)
        if total_weight(sol) + item_weights[i] <= max_weight:
            sol[i] = sol[i] + 1
    return sol


# the better half of the population becomes the parents
def pick_parents(pop):
    pop.sort(key=total_price, reverse=True)
    better_half = pop[:population_size // 2]
    parent1 = random.choice(better_half)
    parent2 = random.choice(better_half)
    return parent1, parent2


# child takes each item count from one of the two parents
def make_child(parent1, parent2):
    child = [0] * n_items
    for i in range(n_items):
        if random.random() < 0.5:
            child[i] = parent1[i]
        else:
            child[i] = parent2[i]
    return child


# change one random item a little
def mutate(sol):
    if random.random() < mutation_chance:
        i = random.randint(0, n_items - 1)
        sol[i] = sol[i] + random.choice([-1, 1])
        if sol[i] < 0:
            sol[i] = 0
    return sol


# if a solution became too heavy, take copies out until it fits
def fix_weight(sol):
    while total_weight(sol) > max_weight:
        i = random.randint(0, n_items - 1)
        if sol[i] > 0:
            sol[i] = sol[i] - 1
    return sol


# main loop
population = []
for i in range(population_size):
    population.append(random_solution())

for gen in range(generations):          # stop after a fixed number of generations
    new_population = []
    for i in range(population_size):
        parent1, parent2 = pick_parents(population)
        child = make_child(parent1, parent2)
        child = mutate(child)
        child = fix_weight(child)
        new_population.append(child)
    # keep the best solution we had so it is never lost
    new_population[0] = max(population, key=total_price)
    population = new_population

best = max(population, key=total_price)
print("best solution:", best)
print("total price:", total_price(best))
print("total weight:", total_weight(best), "/", max_weight)
