
import math


def calculate_fitness(start_position, end_position, poses_below_threshold):

    # Calculate horizontal displacement.
    change_x = end_position[0] - start_position[0]
    change_y = end_position[1] - start_position[1]

    distance = math.sqrt(change_x ** 2 + change_y ** 2)

    # Calculate penalty based on time spent below the fall threshold.
    total_poses = 300
    duration_penalty = 1 - (poses_below_threshold / total_poses)

    # Calculate final fitness.
    fitness = distance * duration_penalty

    return fitness
