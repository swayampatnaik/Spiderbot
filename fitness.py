import math


def calculate_fitness(start_position, end_position, fall_detected):

    # Calculate horizontal displacement.
    change_x = end_position[0] - start_position[0]
    change_y = end_position[1] - start_position[1]

    distance = math.sqrt(change_x ** 2 + change_y ** 2)

    # Penalise chromosomes that cause the spider to fall.
    if fall_detected:
        fitness = distance * 0.25
    else:
        fitness = distance

    return fitness