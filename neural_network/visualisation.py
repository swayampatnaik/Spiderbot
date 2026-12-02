
import matplotlib.pyplot as plt


# DISPLAY ALL NEURAL NETWORK PLOTS IN ONE FIGURE

def plot_all_results(
    loss_history,
    training_inputs,
    training_predictions,
    training_targets,
    testing_inputs,
    testing_predictions,
    testing_targets,
    joint_index=0
):

    fig, axes = plt.subplots(2, 2, figsize=(16, 11))

    # 1. TRAINING LOSS

    epochs = range(1, len(loss_history) + 1)

    axes[0, 0].plot(epochs, loss_history)
    axes[0, 0].set_title("Neural Network Training Loss")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Mean Squared Error (MSE)")
    axes[0, 0].grid(True)


    # 2. PREDICTED JOINT ANGLES

    timesteps = training_inputs[:, 0]

    for joint in range(training_predictions.shape[1]):
        axes[0, 1].plot(
            timesteps,
            training_predictions[:, joint],
            label=f"Joint {joint + 1}"
        )

    axes[0, 1].set_title("Predicted Joint Angles")
    axes[0, 1].set_xlabel("Normalised Timestep")
    axes[0, 1].set_ylabel("Joint Angle (radians)")
    axes[0, 1].grid(True)
    axes[0, 1].legend(fontsize=7, ncol=2)


    # 3. TRAINING DATA COMPARISON

    training_timesteps = training_inputs[:, 0]

    axes[1, 0].plot(
        training_timesteps,
        training_targets[:, joint_index],
        label="Actual GA Angles"
    )

    axes[1, 0].plot(
        training_timesteps,
        training_predictions[:, joint_index],
        label="Predicted Angles"
    )

    axes[1, 0].set_title(
        f"Training Data: Joint {joint_index + 1}"
    )
    axes[1, 0].set_xlabel("Normalised Timestep")
    axes[1, 0].set_ylabel("Joint Angle (radians)")
    axes[1, 0].legend()
    axes[1, 0].grid(True)


    # 4. TESTING DATA COMPARISON

    testing_timesteps = testing_inputs[:, 0]

    axes[1, 1].plot(
        testing_timesteps,
        testing_targets[:, joint_index],
        label="Actual GA Angles"
    )

    axes[1, 1].plot(
        testing_timesteps,
        testing_predictions[:, joint_index],
        label="Predicted Angles"
    )

    axes[1, 1].set_title(
        f"Testing Data: Joint {joint_index + 1}"
    )
    axes[1, 1].set_xlabel("Normalised Timestep")
    axes[1, 1].set_ylabel("Joint Angle (radians)")
    axes[1, 1].legend()
    axes[1, 1].grid(True)


    # DISPLAY AND SAVE FIGURE

    fig.suptitle(
        "Neural Network Training and Evaluation Results",
        fontsize=16
    )

    plt.tight_layout()
    plt.savefig("neural_network_results.png", dpi=300, bbox_inches="tight")
    plt.show()
