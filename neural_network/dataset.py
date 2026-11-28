
import numpy as np


# DATASET PARAMETERS

NUMBER_OF_POSES = 300
NUMBER_OF_JOINTS = 24


# CREATE INPUT DATA
def create_inputs():

    # Create 300 evenly spaced timesteps between 0 and 1.
    inputs = np.linspace(0, 1, NUMBER_OF_POSES)

    # Reshape into a column vector (300, 1).
    inputs = inputs.reshape(-1, 1)

    return inputs



# CREATE TEMPORARY TARGET DATA
def create_targets():

    # Generate 300 poses, each containing 24 joint angles.
    targets = np.zeros((NUMBER_OF_POSES, NUMBER_OF_JOINTS))

    return targets



# CREATE COMPLETE DATASET
def create_dataset():

    inputs = create_inputs()
    targets = create_targets()

    return inputs, targets



# TEST DATASET
if __name__ == "__main__":

    inputs, targets = create_dataset()

    print("Input shape:", inputs.shape)
    print("Target shape:", targets.shape)

    print("\nFirst input:", inputs[0])
    print("First target:", targets[0])