
import os
import csv
import matplotlib.pyplot as plt


# FIND THE LATEST EXPERIMENT

current_folder = os.path.dirname(os.path.abspath(__file__))
results_folder = os.path.join(current_folder, "results")

experiments = [
    folder for folder in os.listdir(results_folder)
    if folder.startswith("experiment_")
    and os.path.isdir(os.path.join(results_folder, folder))
]

if not experiments:
    raise FileNotFoundError("No experiment folders found.")

latest_experiment = sorted(experiments)[-1]

experiment_folder = os.path.join(results_folder, latest_experiment)

# READ EXPERIMENT PARAMETERS
details_file = os.path.join(
    experiment_folder,
    "experiment_details.txt"
)

experiment_details = {}

if os.path.exists(details_file):

    with open(details_file, "r") as file:

        for line in file:

            parameter, value = line.strip().split(":", 1)

            experiment_details[parameter] = value

else:

    print("Experiment details file not found.")
    print("Using default experiment settings.")

    experiment_details = {
        "Population Size": "700",
        "Generations": "26",
        "Selection": "Roulette Wheel",
        "Elitism": "2",
        "Crossover Rate": "0.8",
        "Mutation Rate": "0.001",
        "Mutation Strength": "0.1",
        "Fall Penalty": "Duration-Based (300 Poses)"
    }

statistics_file = os.path.join(
    experiment_folder,
    "generation_statistics.csv"
)


# READ GENERATION STATISTICS
generations = []
best_fitness = []
average_fitness = []
worst_fitness = []

with open(statistics_file, "r", newline="") as file:

    reader = csv.DictReader(file)

    for row in reader:

        generations.append(int(row["generation"]))
        best_fitness.append(float(row["best_fitness"]))
        average_fitness.append(float(row["average_fitness"]))
        worst_fitness.append(float(row["worst_fitness"]))


# PLOT FITNESS AGAINST GENERATION
plt.figure(figsize=(10, 6))

plt.plot(
    generations,
    best_fitness,
    marker="o",
    label="Best Fitness"
)

plt.plot(
    generations,
    average_fitness,
    marker="o",
    label="Average Fitness"
)

plt.plot(
    generations,
    worst_fitness,
    marker="o",
    label="Worst Fitness"
)

plt.xlabel("Generation")
plt.ylabel("Fitness (Distance × Duration Multiplier)")
plt.title(
    f"Genetic Algorithm Fitness Progression\n"
    f"Duration-Based Fall Penalty\n"
    f"{latest_experiment}",
    fontsize=13
)

# Display experiment parameters underneath the title.
parameter_text = (
    f"Population: {experiment_details['Population Size']} | "
    f"Selection: {experiment_details['Selection']} | "
    f"Elitism: {experiment_details['Elitism']}\n"
    f"Crossover: {experiment_details['Crossover Rate']} | "
    f"Mutation: {experiment_details['Mutation Rate']} | "
    f"Mutation Strength: {experiment_details['Mutation Strength']} | "
    f"Fall Penalty: Duration-Based"
)

plt.gcf().text(
    0.5, 0.91,
    parameter_text,
    ha="center",
    fontsize=9
)

plt.xticks(generations)
plt.grid(True)
plt.legend()

plt.tight_layout(rect=[0, 0, 1, 0.85])

# Save the graph in the experiment folder.
graph_file = os.path.join(
    experiment_folder,
    "fitness_progression.png"
)

plt.savefig(graph_file, dpi=300)

print("Graph saved to:", graph_file)

plt.show()
