
import numpy as np
import os
import matplotlib.pyplot as plt


# DATASET PARAMETERS

NUMBER_OF_POSES = 300
NUMBER_OF_JOINTS = 24


def create_inputs():
    timesteps = np.linspace(0, 1, NUMBER_OF_POSES)

    inputs = np.column_stack([
        timesteps,
        np.sin(2 * np.pi * timesteps),
        np.cos(2 * np.pi * timesteps),
        np.sin(4 * np.pi * timesteps),
        np.cos(4 * np.pi * timesteps),
        np.sin(8 * np.pi * timesteps),
        np.cos(8 * np.pi * timesteps),
        np.sin(16 * np.pi * timesteps),
        np.cos(16 * np.pi * timesteps),
        np.sin(32 * np.pi * timesteps),
        np.cos(32 * np.pi * timesteps),
        np.sin(64 * np.pi * timesteps),
        np.cos(64 * np.pi * timesteps)
    ])

    return inputs


# LOAD GA-GENERATED TARGET DATA
def create_targets():

    dataset_path = os.path.join(
        os.path.dirname(__file__),
        "..",
        "results",
        "experiment_20261129_145852",
        "best_chromosome_025.csv"
    )

    targets = np.loadtxt(dataset_path, delimiter=",")

    # Check that the GA data has the expected dimensions.
    if targets.shape != (NUMBER_OF_POSES, NUMBER_OF_JOINTS):
        raise ValueError(
            f"Expected target shape ({NUMBER_OF_POSES}, "
            f"{NUMBER_OF_JOINTS}), but received {targets.shape}"
        )

    return targets


# CREATE COMPLETE DATASET
def create_dataset():

    inputs = create_inputs()
    targets = create_targets()

    # Calculate changes in joint angles between consecutive poses.
    angle_changes = np.abs(np.diff(targets, axis=0))

    print("\nAverage frame-to-frame angle change:", np.mean(angle_changes))
    print("Maximum frame-to-frame angle change:", np.max(angle_changes))

    return inputs, targets


# TEST DATASET
if __name__ == "__main__":

    inputs, targets = create_dataset()

    print("Input shape:", inputs.shape)
    print("Target shape:", targets.shape)

    print("\nFirst input:", inputs[0])
    print("First target:", targets[0])

    print("\nMinimum joint angle:", np.min(targets))
    print("Maximum joint angle:", np.max(targets))
    print("Mean joint angle:", np.mean(targets))

    # Plot the actual GA movement of joint 1.
    plt.figure(figsize=(10, 5))
    plt.plot(inputs[:, 0], targets[:, 0])

    plt.title("GA Joint 1 Movement")
    plt.xlabel("Timestep")
    plt.ylabel("Joint Angle (radians)")
    plt.grid(True)
    plt.tight_layout()
    plt.show()
