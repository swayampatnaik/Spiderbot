# Genetic Algorithm – Spider Walking Simulation

## 1. Overview

This project uses a Genetic Algorithm (GA) to evolve walking gaits for an eight-legged spider robot in Webots.

Each candidate solution represents a complete walking gait consisting of 300 frames, with 24 joint angles per frame. The Genetic Algorithm generates different gaits, evaluates their performance in the Webots simulation and evolves the population over multiple generations to find better walking movements.

The fitness function rewards the spider for travelling further across the horizontal plane while penalising it for spending time below the defined fall-height threshold.

## 2. Project Structure

The project is organised into two main directories:

```text
Spiderbot/
│
├── code/
│   ├── chromosome.py
│   ├── fitness.py
│   ├── evaluation.py
│   ├── genetic_algorithm.py
│   ├── plot.py
│   │
│   └── results/
│       └── experiment_*/
│
└── Spider_world_demo/
    └── controllers/
        └── ga_controller/
            ├── ga_controller.py
            ├── gait.csv
            ├── evaluation_result.csv
            ├── status.txt
            ├── run_request.txt
            ├── ready.txt
            └── evaluation_id.txt
```

**Important:** `ga_controller.py` must remain inside the Webots project's `controllers/ga_controller/` directory. It should not be moved into the main `code` directory, as Webots uses this location to find and execute the controller.

The other Python files belong in the `code` directory.

## 3. Python Files

Each Python file has a specific responsibility within the Genetic Algorithm.

- **chromosome.py** – Defines the chromosome structure, joint ordering, motor angle limits and functions for generating random chromosomes and populations.
- **fitness.py** – Calculates the fitness of a candidate gait using horizontal displacement and a duration-based penalty for falling below the height threshold.
- **evaluation.py** – Handles communication between the Genetic Algorithm and Webots. It sends chromosomes to the simulation and retrieves their evaluation results.
- **genetic_algorithm.py** – Implements the main Genetic Algorithm, including selection, crossover, mutation, elitism and generation management. It also saves experiment results.
- **plot.py** – Reads the statistics from the latest experiment and generates a graph showing the best, average and worst fitness across generations.
- **ga_controller.py** – Runs inside Webots, applies the candidate gait to the spider's motors, monitors its movement and records the evaluation results.

## 4. Genetic Algorithm Configuration

The current Genetic Algorithm uses the following parameters:

| Parameter | Value |
|---|---:|
| Population size | 700 |
| Number of generations | 25(26 populations evaluated, including the initial population) |
| Selection method | Roulette Wheel |
| Elitism count | 2 |
| Crossover method | Uniform Crossover |
| Crossover rate | 0.8 |
| Mutation rate | 0.001 |
| Mutation strength | 0.1 radians |
| Frames per chromosome | 300 |
| Joint angles per frame | 24 |

Each chromosome therefore contains 7,200 joint-angle values.

The Genetic Algorithm uses roulette wheel selection to favour chromosomes with higher fitness. Uniform crossover combines two selected parent chromosomes, while mutation introduces small random changes to individual joint angles. Elitism ensures that the two best chromosomes from each generation are carried into the next generation unchanged.

## 5. Fitness Evaluation

Each candidate gait is tested in Webots to measure how well the spider moves.

The fitness function considers two measurements:

- **Horizontal displacement:** The distance travelled between the starting and ending GPS positions, regardless of direction.
- **Duration penalty:** Reduces the fitness score according to how many of the 300 poses the spider spends below the fall-height threshold.

The fitness calculation is:

```python
duration_penalty = 1 - (poses_below_threshold / 300)
fitness = distance * duration_penalty
```

A higher fitness score indicates that the spider travelled further while spending less time below the fall threshold.

The controller uses a fall-height threshold of 0.14 metres.

## 6. Running the Genetic Algorithm

### Requirements

The following software and libraries are required:

- Python 3
- NumPy
- Matplotlib
- Webots (with the supplied Spider World Demo project)

The Python libraries can be installed using:

```bash
pip install numpy matplotlib
```

### Execution

1. Open the `Spider_world_demo` project in Webots.
2. Ensure that the spider is configured to use `ga_controller` as its controller.
3. Leave Webots running so that the controller can communicate with the Python scripts.
4. Open a terminal in the `code` directory.
5. Run the Genetic Algorithm:

```bash
python genetic_algorithm.py
```

The Genetic Algorithm will generate a population of candidate gaits and evaluate them one at a time in Webots.

The Webots controller waits for each new gait, executes its 300 poses and sends the evaluation results back to the Python program. Once the evaluation is complete, the simulation world is reloaded before the next candidate is tested.

**Note:** The initial population and subsequent generations can take a considerable amount of time to evaluate because every chromosome requires a Webots simulation.

## 7. Results and Visualisation

Each experiment automatically creates a separate timestamped directory inside `code/results/`.

The experiment directory contains:

- `experiment_details.txt` – Records the parameters used for the experiment.
- `generation_statistics.csv` – Stores the best, average and worst fitness for each generation, along with other statistics.
- `best_chromosome_XXX.csv` – Stores the best chromosome from each generation.
- `generation_XXX.npz` – Store the population and fitness information for each generation.
- `fitness_progression.png` – Graph showing how fitness changes across generations.

To generate the fitness progression graph, run:

```bash
python plot.py
```

The script automatically selects the latest experiment folder, reads its generation statistics and saves the resulting graph in that experiment's directory.

## 8. Summary

The Genetic Algorithm combines Python-based evolutionary computation with Webots simulation to develop and evaluate walking gaits for the spider robot. By repeatedly selecting, combining and mutating candidate solutions based on their fitness, the algorithm attempts to produce improved walking movements over successive generations.