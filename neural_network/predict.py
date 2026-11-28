import numpy as np
import os

from neural_network import forward_propagation
from visualisation import plot_predicted_angles, plot_joint_comparison
from dataset import create_dataset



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


# EVALUATE NETWORK PREDICTIONS
def evaluate_predictions(predictions, targets):

    mse = np.mean((predictions - targets) ** 2)

    mae = np.mean(np.abs(predictions - targets))

    print("\nMODEL EVALUATION")
    print("----------------")
    print("Mean Squared Error:", mse)
    print("Mean Absolute Error:", mae)


# TEST PREDICTION
if __name__ == "__main__":

    # Load trained model.
    parameters = load_model()

    # Generate predictions for a range of timesteps.
    timesteps = np.linspace(0, 1, 300).reshape(-1, 1)

    predictions, cache = forward_propagation(timesteps, parameters)

    print("Number of timesteps:", len(timesteps))
    print("Prediction shape:", predictions.shape)
    print("Predicted joint angles:", predictions)

    # LOAD ORIGINAL GA TARGETS
    inputs, targets = create_dataset()

    # EVALUATE PREDICTIONS
    evaluate_predictions(predictions, targets)

    plot_joint_comparison(predictions, targets)

    # Plot the predicted joint angles.
    plot_predicted_angles(predictions)