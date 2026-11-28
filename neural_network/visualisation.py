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