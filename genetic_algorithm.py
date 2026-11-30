import os
import csv
import numpy as np

from chromosome import (create_population, minimum_angles, maximum_angles)


#PARAMETERS

POPULATION_SIZE = 700
NUM_GENERATIONS = 25

#SELECTION PARAMETERS
#TOURNAMENT_SIZE = 3

#ELITISM PARAMETERS
ELITE_COUNT = 2

#CROSSOVER PARAMETERS
CROSSOVER_RATE = 0.8

#MUTATION PARAMETERS
MUTATION_RATE = 0.001
MUTATION_STRENGTH = 0.1


#RESULTS FOLDER PATH

from datetime import datetime

current_folder = os.path.dirname(os.path.abspath(__file__))
results_folder = os.path.join(current_folder, "results")

# Create results folder if it doesn't exist
os.makedirs(results_folder, exist_ok=True)

# # RESUME EXISTING EXPERIMENT
# experiment_name = "experiment_20261129_145852"

# experiment_folder = os.path.join(results_folder, experiment_name)

# if not os.path.exists(experiment_folder):
#     raise FileNotFoundError("Experiment folder not found!")

#Create a unique folder for this experiment
experiment_name = datetime.now().strftime("experiment_%Y%m%d_%H%M%S")
experiment_folder = os.path.join(results_folder, experiment_name)

os.makedirs(experiment_folder, exist_ok=False)

# SAVE EXPERIMENT PARAMETERS
experiment_details = {
    "Population Size": POPULATION_SIZE,
    "Generations": NUM_GENERATIONS,
    "Selection": "Roulette Wheel",
    "Elitism": ELITE_COUNT,
    "Crossover Rate": CROSSOVER_RATE,
    "Mutation Rate": MUTATION_RATE,
    "Mutation Strength": MUTATION_STRENGTH,
    "Fall Penalty": 0.25
}

details_file = os.path.join(
    experiment_folder,
    "experiment_details.txt"
)

with open(details_file, "w") as file:

    for parameter, value in experiment_details.items():
        file.write(f"{parameter}: {value}\n")



#SELECTION FUNCTION

def selection(population, fitness_scores):

    #TOURNAMENT SELECTION.
    #Randomly selects three chromosomes and returnsthe one with the highest fitness.

    #contestants = np.random.choice(len(population), size=TOURNAMENT_SIZE, replace=False)

    #best_contestant = contestants[np.argmax(fitness_scores[contestants])]

    #return population[best_contestant].copy()

    # ROULETTE WHEEL SELECTION
    # Calculate the total fitness of the population.
    total_fitness = np.sum(fitness_scores)

    # Handle the situation where every chromosome has zero fitness.
    if total_fitness == 0:

        probabilities = np.ones(len(population)) / len(population)

    else:

        # Calculate the selection probability of each chromosome.
        probabilities = fitness_scores / total_fitness

    # Randomly select one chromosome using roulette wheel selection.
    selected_index = np.random.choice(
        len(population),
        p=probabilities
    )

    return population[selected_index].copy()


#CROSSOVER FUNCTION

def crossover(parent1, parent2):

    if np.random.random() > CROSSOVER_RATE:
        return parent1.copy(), parent2.copy()

    # generate a random mask for crossover   
    mask = np.random.random(parent1.shape) < 0.5

    # creating 2 offspring by swapping genes based on the mask
    child1 = np.where(mask, parent1, parent2)
    child2 = np.where(mask, parent2, parent1)

    return child1, child2



#MUTATION FUNCTION

def mutation(chromosome):

    # Make a copy so the original chromosome is not changed.
    mutated_chromosome = chromosome.copy()

    # Decide which genes will be mutated.
    mutation_mask = np.random.random(chromosome.shape) < MUTATION_RATE

    # Generate small random changes for the selected genes.
    random_changes = np.random.normal(
        loc=0.0,
        scale=MUTATION_STRENGTH,
        size=chromosome.shape
    )

    # Apply changes only to the genes selected.
    mutated_chromosome[mutation_mask] += random_changes[mutation_mask]

    # Keep every joint angle within its Webots motor limits.
    mutated_chromosome = np.clip(
        mutated_chromosome,
        minimum_angles,
        maximum_angles
    )

    # Return the chromosome after mutation.
    return mutated_chromosome



#NEXT GENERATION FUNCTION

def create_next_generation(population, fitness_scores):

    # Create a new population.
    new_population = []

    # ELITISM
    # Find the indices of the two chromosomes with the highest fitness.
    elite_indices = np.argsort(fitness_scores)[-ELITE_COUNT:]

    # Copy the elite chromosomes directly into the new population.
    # Reverse the order so the best chromosome is first.
    for index in elite_indices[::-1]:
        new_population.append(population[index].copy())

    # GENERATE THE REMAINING OFFSPRING
    while len(new_population) < POPULATION_SIZE:

        # Select two parents.
        parent1 = selection(population, fitness_scores)
        parent2 = selection(population, fitness_scores)

        # Produce two offspring.
        child1, child2 = crossover(parent1, parent2)

        # Mutate the offspring.
        child1 = mutation(child1)
        child2 = mutation(child2)

        # Add offspring to the new population.
        new_population.append(child1)

        if len(new_population) < POPULATION_SIZE:
            new_population.append(child2)

    return np.array(new_population)



#FUNCTION TO SAVE GENERATION RESULTS

def save_generation(generation, population, fitness_scores):
    # Save the population and fitness scores to a CSV file

    generation_file = os.path.join(experiment_folder, f"generation_{generation:03d}.npz")

    np.savez_compressed(generation_file, chromosomes=population, fitness=fitness_scores)


    # Calculate generation statistics.
    best_fitness = np.max(fitness_scores)

    average_fitness = np.mean(fitness_scores)

    worst_fitness = np.min(fitness_scores)

    fitness_std = np.std(fitness_scores)

    best_index = np.argmax(fitness_scores)

    # Save the best chromosome of the generation to a separate CSV file.
    best_chromosome = population[best_index]

    best_chromosome_file = os.path.join(experiment_folder, f"best_chromosome_{generation:03d}.csv")

    with open(best_chromosome_file, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerows(best_chromosome)

    # Save summary statistics.
    statistics_file = os.path.join(experiment_folder,"generation_statistics.csv")

    file_exists = os.path.exists(statistics_file)

    with open(statistics_file, "a", newline="") as file:

        writer = csv.writer(file)

        if not file_exists:

            writer.writerow([
                "generation",
                "best_fitness",
                "average_fitness",
                "worst_fitness",
                "fitness_std",
                "best_chromosome_index"
            ])

        writer.writerow([
            generation,
            best_fitness,
            average_fitness,
            worst_fitness,
            fitness_std,
            best_index
        ])

    print("\nGeneration:", generation)
    print("Best fitness:", best_fitness)
    print("Average fitness:", average_fitness)
    print("Worst fitness:", worst_fitness)
    print("Fitness standard deviation:", fitness_std)

    print("Results saved:", generation_file)




# LOAD SAVED GENERATION CHECKPOINT
def load_checkpoint(generation):

    checkpoint_file = os.path.join(
        experiment_folder,
        f"generation_{generation:03d}.npz"
    )

    if not os.path.exists(checkpoint_file):
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_file}"
        )

    checkpoint = np.load(checkpoint_file)

    population = checkpoint["chromosomes"]
    fitness_scores = checkpoint["fitness"]

    print("\nCheckpoint loaded successfully.")
    print("Generation:", generation)
    print("Population shape:", population.shape)
    print("Fitness shape:", fitness_scores.shape)

    return population, fitness_scores


#MAIN GENETIC ALGORITHM FUNCTION/LOOP

def genetic_algorithm(evaluate_population):
    print("Starting Genetic Algorithm...")

    print("\nCreating initial population...")

    population = np.array(create_population(POPULATION_SIZE))

    print("Population created with size:", len(population))
    print("Chromosome shape:", population[0].shape)

    #########################################################################################################
    # Resume algorithm loop incase of crash or interruption.

    # print("Resuming Genetic Algorithm...")


    # # Load the completed generation 19 checkpoint.
    # population, fitness_scores = load_checkpoint(19)

    # # Start with generation 20.
    # start_generation = 20

    # print("Population created with size:", len(population))
    # print("Chromosome shape:", population[0].shape)

    # # Resume the genetic algorithm.
    # for generation in range(start_generation, NUM_GENERATIONS + 1):

    #     print("\nCreating generation:", generation)

    #     # Create the next population using the previous generation.
    #     population = create_next_generation(population, fitness_scores)

    #     print("Next generation created with population size:", len(population))

    #     print("\nEvaluating generation:", generation)

    #     # Evaluate the new population.
    #     fitness_scores = evaluate_population(population)

    #     # Check that every chromosome has a fitness score.
    #     if fitness_scores.shape != (POPULATION_SIZE,):
    #         raise ValueError(
    #             "The evaluator must return exactly "
    #             f"{POPULATION_SIZE} fitness scores."
    #         )

    #     if not np.all(np.isfinite(fitness_scores)):
    #         raise ValueError("Fitness scores contain invalid values.")

    #     # Save the generation results.
    #     save_generation(generation, population, fitness_scores)

    # print("\nGenetic Algorithm completed.")
    
    ##########################################################################################################


    #main evaluation loop
    for generation in range(NUM_GENERATIONS + 1):

        print("\nEvaluating generation:", generation)

        # Evaluate the fitness of the population.
        fitness_scores = evaluate_population(population)

        # Check that every chromosome has a fitness score.
        if fitness_scores.shape != (POPULATION_SIZE,):

            raise ValueError(
                "The evaluator must return exactly "
                f"{POPULATION_SIZE} fitness scores."
            )

        if not np.all(np.isfinite(fitness_scores)):

            raise ValueError(
                "Fitness scores contain invalid values."
            )        

        # Save the current generation's results.
        save_generation(generation, population, fitness_scores)

        # Stop after the final generation has been evaluated.
        if generation == NUM_GENERATIONS:

            break

        # Create the next generation.
        population = create_next_generation(population, fitness_scores)

        print("Next generation created with population size:", len(population))


    print("\nGenetic Algorithm completed.")


if __name__ == "__main__":

    # Run the genetic algorithm with the evaluate_population function.
    from evaluation import evaluate_population

    genetic_algorithm(evaluate_population)