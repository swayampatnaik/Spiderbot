import numpy as np
from evaluation import evaluate_chromosome

# Load the best chromosome from generation 5.
chromosome = np.loadtxt(
    "results/experiment_20261128_212754/best_chromosome_005.csv",
    delimiter=","
)

print("Chromosome shape:", chromosome.shape)

# Evaluate it in Webots.
fitness = evaluate_chromosome(chromosome)

print("\nFINAL TEST RESULT")
print("Fitness:", fitness)