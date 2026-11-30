
import matplotlib.pyplot as plt


# PLOT TRAINING LOSS

def plot_loss(loss_history):

    epochs = range(1, len(loss_history) + 1)

    plt.figure(figsize=(10, 5))

    plt.plot(epochs, loss_history)

    plt.title("Neural Network Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Mean Squared Error (MSE)")

    plt.grid(True)

    plt.tight_layout()
    plt.show()


# PLOT PREDICTED JOINT ANGLES

def plot_predicted_angles(predictions, inputs=None):

    if inputs is None:
        timesteps = range(len(predictions))
    else:
        timesteps = inputs.flatten()

    plt.figure(figsize=(12, 6))

    for joint in range(predictions.shape[1]):
        plt.plot(timesteps, predictions[:, joint], label=f"Joint {joint + 1}")

    plt.title("Neural Network Predicted Joint Angles")
    plt.xlabel("Normalised Timestep")
    plt.ylabel("Joint Angle (radians)")
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


# COMPARE ACTUAL AND PREDICTED JOINT ANGLES

def plot_joint_comparison(inputs, predictions, targets, joint_index=0):

    timesteps = inputs.flatten()

    plt.figure(figsize=(10, 5))

    plt.plot(timesteps, targets[:, joint_index], label="Actual GA Angles")
    plt.plot(timesteps, predictions[:, joint_index], label="Predicted Angles")

    plt.title(f"Testing Data: Joint {joint_index + 1}")
    plt.xlabel("Normalised Timestep")
    plt.ylabel("Joint Angle (radians)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


# COMPARE TRAINING JOINT ANGLES

def plot_training_comparison(inputs, predictions, targets, joint_index=0):

    timesteps = inputs.flatten()

    plt.figure(figsize=(10, 5))

    plt.plot(
        timesteps,
        targets[:, joint_index],
        label="Actual GA Angles"
    )

    plt.plot(
        timesteps,
        predictions[:, joint_index],
        label="Predicted Angles"
    )

    plt.title(f"Training Data: Joint {joint_index + 1}")
    plt.xlabel("Normalised Timestep")
    plt.ylabel("Joint Angle (radians)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
