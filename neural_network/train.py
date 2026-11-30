import numpy as np
import os

from visualisation import (
    plot_loss,
    plot_joint_comparison,
    plot_predicted_angles,
    plot_training_comparison
)
from dataset import create_dataset
from neural_network import (
    create_network,
    forward_propagation,
    calculate_loss,
    backward_propagation,
    update_parameters
)


# TRAINING PARAMETERS
LEARNING_RATE = 0.005
EPOCHS = 15000

# TRAIN NEURAL NETWORK

def train_network():

    # Load training dataset.
    inputs, targets = create_dataset()

    # Split dataset into training and testing sets.
    rng = np.random.default_rng(42)

    indices = rng.permutation(len(inputs))
    split_index = int(len(inputs) * 0.8)

    train_indices = np.sort(indices[:split_index])
    test_indices = np.sort(indices[split_index:])

    train_inputs = inputs[train_indices]
    train_targets = targets[train_indices]

    test_inputs = inputs[test_indices]
    test_targets = targets[test_indices]

    print("Training input shape:", train_inputs.shape)
    print("Training target shape:", train_targets.shape)
    print("Testing input shape:", test_inputs.shape)
    print("Testing target shape:", test_targets.shape)

    # Initialise neural network.
    parameters = create_network()

    # Store loss values for each epoch.
    loss_history = []

    # Training loop.
    for epoch in range(EPOCHS):

        # Forward propagation using training data.
        predictions, cache = forward_propagation(train_inputs, parameters)

        # Calculate training prediction error.
        loss = calculate_loss(predictions, train_targets)

        # Backpropagation.
        gradients = backward_propagation(
            predictions, train_targets, parameters, cache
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

    # Generate predictions for training data.
    train_predictions, _ = forward_propagation(train_inputs, parameters)

    # Calculate final training loss.
    train_loss = calculate_loss(train_predictions, train_targets)

    # Evaluate network using unseen testing data.
    test_predictions, _ = forward_propagation(test_inputs, parameters)

    test_loss = calculate_loss(test_predictions, test_targets)

    print("\nTesting completed!")
    print(f"Training loss: {train_loss:.6f}")
    print(f"Testing loss: {test_loss:.6f}")

    return (
        parameters,
        loss_history,
        train_loss,
        test_loss,
        train_inputs,
        test_inputs,
        train_predictions,
        train_targets,
        test_predictions,
        test_targets
    )

# RUN TRAINING
if __name__ == "__main__":

    (
        parameters,
        loss_history,
        train_loss,
        test_loss,
        train_inputs,
        test_inputs,
        train_predictions,
        train_targets,
        test_predictions,
        test_targets
    ) = train_network()
    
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

    # Display predicted joint angles across training data.
    plot_predicted_angles(train_predictions, train_inputs)

    # Compare predicted and actual angles for joint 1.
    plot_joint_comparison(
        test_inputs,
        test_predictions,
        test_targets,
        joint_index=0
    )

    # Compare predicted and actual angles for joint 1 in training data.
    plot_training_comparison(
        train_inputs,
        train_predictions,
        train_targets,
        joint_index=0
    )
