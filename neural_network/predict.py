import numpy as np
import os

from neural_network import forward_propagation


# LOAD TRAINED MODEL
def load_model():

    model_path = os.path.join(
        os.path.dirname(__file__),
        "model_parameters.npz"
    )

    saved_parameters = np.load(model_path)

    parameters = (
        saved_parameters["weights_1"],
        saved_parameters["biases_1"],
        saved_parameters["weights_2"],
        saved_parameters["biases_2"],
        saved_parameters["weights_3"],
        saved_parameters["biases_3"]
    )

    return parameters



# PREDICT JOINT ANGLES
def predict_angles(timestep, parameters):

    # Convert timestep into a NumPy input array.
    inputs = np.array([[timestep]])

    # Generate joint angle predictions.
    predictions, cache = forward_propagation(inputs, parameters)

    return predictions


# TEST PREDICTION
if __name__ == "__main__":

    # Load trained model.
    parameters = load_model()

    # Choose a sample timestep.
    timestep = 0.5

    # Predict joint angles.
    predictions = predict_angles(timestep, parameters)

    print("Input timestep:", timestep)
    print("Prediction shape:", predictions.shape)
    print("Predicted joint angles:", predictions)