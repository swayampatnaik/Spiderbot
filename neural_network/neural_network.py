import numpy as np

np.random.seed(42)

# NEURAL NETWORK PARAMETERS

INPUT_SIZE = 13
HIDDEN_SIZE = 256
OUTPUT_SIZE = 24

# INITIALISE NETWORK PARAMETERS
def initialise_parameters():

    # Input layer to hidden layer 1.
    weights_1 = np.random.randn(INPUT_SIZE, HIDDEN_SIZE) * np.sqrt(
        2 / (INPUT_SIZE + HIDDEN_SIZE)
    )
    biases_1 = np.zeros((1, HIDDEN_SIZE))

    # Hidden layer 1 to hidden layer 2.
    weights_2 = np.random.randn(HIDDEN_SIZE, HIDDEN_SIZE) * np.sqrt(
        2 / (HIDDEN_SIZE + HIDDEN_SIZE)
    )
    biases_2 = np.zeros((1, HIDDEN_SIZE))

    # Hidden layer 2 to output layer.
    weights_3 = np.random.randn(HIDDEN_SIZE, OUTPUT_SIZE) * np.sqrt(
        2 / (HIDDEN_SIZE + OUTPUT_SIZE)
    )
    biases_3 = np.zeros((1, OUTPUT_SIZE))

    return weights_1, biases_1, weights_2, biases_2, weights_3, biases_3


# ACTIVATION FUNCTION USING TAN HYPERBOLIC FUNCTION
def tanh(x):
    return np.tanh(x)


def tanh_derivative(x):
    return 1 - np.tanh(x) ** 2


# FORWARD PROPAGATION
def forward_propagation(inputs, parameters):

    weights_1, biases_1, weights_2, biases_2, weights_3, biases_3 = parameters

    # First hidden layer.
    z1 = np.dot(inputs, weights_1) + biases_1
    a1 = tanh(z1)

    # Second hidden layer.
    z2 = np.dot(a1, weights_2) + biases_2
    a2 = tanh(z2)

    # Output layer (linear activation).
    predictions = np.dot(a2, weights_3) + biases_3

    # Store intermediate values for backpropagation.
    cache = (inputs, z1, a1, z2, a2)

    return predictions, cache


# INITIALISE NEURAL NETWORK
def create_network():

    parameters = initialise_parameters()
    return parameters


# MEAN SQUARED ERROR LOSS FUNCTION
def calculate_loss(predictions, targets):

    loss = np.mean((predictions - targets) ** 2)
    return loss



# BACKPROPAGATION
def backward_propagation(predictions, targets, parameters, cache):

    # Retrieve network parameters.
    weights_1, biases_1, weights_2, biases_2, weights_3, biases_3 = parameters

    # Retrieve cached forward propagation values.
    inputs, z1, a1, z2, a2 = cache

    # Calculate output layer error.
    d_predictions = 2 * (predictions - targets) / predictions.size

    # Calculate gradients for output layer.
    d_weights_3 = np.dot(a2.T, d_predictions)
    d_biases_3 = np.sum(d_predictions, axis=0, keepdims=True)

    # Pass error backwards through second hidden layer.
    d_a2 = np.dot(d_predictions, weights_3.T)
    d_z2 = d_a2 * tanh_derivative(z2)

    d_weights_2 = np.dot(a1.T, d_z2)
    d_biases_2 = np.sum(d_z2, axis=0, keepdims=True)

    # Pass error backwards through first hidden layer.
    d_a1 = np.dot(d_z2, weights_2.T)
    d_z1 = d_a1 * tanh_derivative(z1)

    d_weights_1 = np.dot(inputs.T, d_z1)
    d_biases_1 = np.sum(d_z1, axis=0, keepdims=True)

    # Return all calculated gradients.
    gradients = (
        d_weights_1, d_biases_1,
        d_weights_2, d_biases_2,
        d_weights_3, d_biases_3
    )

    return gradients



# UPDATE NETWORK PARAMETERS
def update_parameters(parameters, gradients, learning_rate):

    weights_1, biases_1, weights_2, biases_2, weights_3, biases_3 = parameters

    d_weights_1, d_biases_1, d_weights_2, d_biases_2, d_weights_3, d_biases_3 = gradients

    # Update weights and biases using gradient descent.
    weights_1 -= learning_rate * d_weights_1
    biases_1 -= learning_rate * d_biases_1

    weights_2 -= learning_rate * d_weights_2
    biases_2 -= learning_rate * d_biases_2

    weights_3 -= learning_rate * d_weights_3
    biases_3 -= learning_rate * d_biases_3

    return parameters



# TEST NEURAL NETWORK
if __name__ == "__main__":

    # Create the network.
    parameters = create_network()

    # Generate a sample input.
    sample_input = np.zeros((1, INPUT_SIZE))

    # Generate a prediction.
    prediction, cache = forward_propagation(sample_input, parameters)

    print("Input shape:", sample_input.shape)
    print("Prediction shape:", prediction.shape)
    print("Predicted joint angles:", prediction)

    # Create sample target values.
    sample_targets = np.zeros((1, 24))

    # Calculate prediction error.
    loss = calculate_loss(prediction, sample_targets)

    print("Mean Squared Error:", loss)

    # Test one training update.
    learning_rate = 0.001

    # Calculate gradients.
    gradients = backward_propagation(
        prediction, sample_targets, parameters, cache
    )

    # Update network parameters.
    parameters = update_parameters(
        parameters, gradients, learning_rate
    )

    # Generate a new prediction.
    updated_prediction, updated_cache = forward_propagation(
        sample_input, parameters
    )

    # Calculate the updated loss.
    updated_loss = calculate_loss(
        updated_prediction, sample_targets
    )

    print("Loss after update:", updated_loss)