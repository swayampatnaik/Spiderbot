import numpy as np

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