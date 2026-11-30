
import numpy as np
import os

from dataset import create_inputs
from neural_network import forward_propagation


# FILE PATHS
folder_path = os.path.dirname(__file__)

model_path = os.path.join(
    folder_path,
    "model_parameters.npz"
)

output_path = os.path.join(
    folder_path,
    "nn_generated_gait.csv"
)


# LOAD INPUTS
inputs = create_inputs()


# LOAD TRAINED MODEL
saved_model = np.load(model_path)

parameters = (
    saved_model["weights_1"],
    saved_model["biases_1"],
    saved_model["weights_2"],
    saved_model["biases_2"],
    saved_model["weights_3"],
    saved_model["biases_3"]
)


# GENERATE JOINT ANGLES
predictions, _ = forward_propagation(inputs, parameters)


# APPLY JOINT LIMITS
minimum_angles = np.tile(
    [-1.5708, -1.5708, -2.0],
    8
)

maximum_angles = np.tile(
    [1.5708, 1.5708, 1.0],
    8
)

clipped_predictions = np.clip(
    predictions,
    minimum_angles,
    maximum_angles
)

clipped_count = np.sum(predictions != clipped_predictions)


# SAVE GENERATED GAIT
np.savetxt(
    output_path,
    clipped_predictions,
    delimiter=","
)


# DISPLAY RESULTS
print("NN gait generated successfully!")
print("Input shape:", inputs.shape)
print("Output shape:", clipped_predictions.shape)
print("Values clipped:", clipped_count)
print("Minimum angle:", np.min(clipped_predictions))
print("Maximum angle:", np.max(clipped_predictions))
print("Saved to:", output_path)
