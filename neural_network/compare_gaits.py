
import numpy as np
import matplotlib.pyplot as plt

from dataset import create_dataset


# LOAD GA AND NN GAITS

inputs, ga_gait = create_dataset()

nn_gait = np.loadtxt(
    "neural_network/nn_generated_gait.csv",
    delimiter=","
)

angle_errors = np.abs(ga_gait - nn_gait)

print("\nMean absolute angle error:", np.mean(angle_errors))
print("Maximum absolute angle error:", np.max(angle_errors))
print("GA angle range:", np.min(ga_gait), "to", np.max(ga_gait))
print("NN angle range:", np.min(nn_gait), "to", np.max(nn_gait))


# SELECT JOINTS TO COMPARE

joint_indices = [0, 1, 2, 12, 13, 14]

joint_names = [
    "R1 Hip",
    "R1 Thigh",
    "R1 Knee",
    "L1 Hip",
    "L1 Thigh",
    "L1 Knee"
]


# CREATE COMPARISON GRAPHS

fig, axes = plt.subplots(2, 3, figsize=(15, 8))

for i, ax in enumerate(axes.flat):

    joint = joint_indices[i]

    ax.plot(
        inputs[:, 0],
        ga_gait[:, joint],
        label="GA Target",
        linewidth=1.5
    )

    ax.plot(
        inputs[:, 0],
        nn_gait[:, joint],
        label="NN Prediction",
        linewidth=1.5
    )

    ax.set_title(joint_names[i])
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Joint Angle (radians)")
    ax.grid(True)
    ax.legend()

plt.suptitle("GA vs Neural Network Joint Angles")
plt.tight_layout()
plt.show()
