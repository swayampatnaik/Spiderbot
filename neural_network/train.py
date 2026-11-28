import numpy as np
import os

from visualisation import plot_loss
from dataset import create_dataset
from neural_network import (
    create_network,
    forward_propagation,
    calculate_loss,
    backward_propagation,
    update_parameters
)


# TRAINING PARAMETERS
LEARNING_RATE = 0.001
EPOCHS = 1000

# TRAIN NEURAL NETWORK

def train_network():

    # Load training dataset.
    inputs, targets = create_dataset()

    # Initialise neural network.
    parameters = create_network()

    # Store loss values for each epoch.
    loss_history = []

    # Training loop.
    for epoch in range(EPOCHS):

        # Forward propagation.
        predictions, cache = forward_propagation(inputs, parameters)

        # Calculate prediction error.
        loss = calculate_loss(predictions, targets)

        # Backpropagation.
        gradients = backward_propagation(
            predictions, targets, parameters, cache
        )

        # Update network parameters.
        parameters = update_parameters(
            parameters, gradients, LEARNING_RATE
        )

        # Save loss.
        loss_history.append(loss)

        # Display progress every 100 epochs.
        if (epoch + 1) % 100 == 0:
            print(f"Epoch {epoch + 1}/{EPOCHS} - Loss: {loss:.6f}")

    return parameters, loss_history


# RUN TRAINING
if __name__ == "__main__":

    parameters, loss_history = train_network()
    
    # Save trained network parameters.
    model_path = os.path.join(
        os.path.dirname(__file__),
        "model_parameters.npz"
    )

    np.savez(
        model_path,
        weights_1=parameters[0],
        biases_1=parameters[1],
        weights_2=parameters[2],
        biases_2=parameters[3],
        weights_3=parameters[4],
        biases_3=parameters[5]
    )

    print("\nTraining completed!")
    print("Initial loss:", loss_history[0])
    print("Final loss:", loss_history[-1])

    print("Model saved to:", model_path)
    
    # Display training loss graph.
    plot_loss(loss_history)

