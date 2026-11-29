import numpy as np

checkpoint = np.load(
    r"results\experiment_20261128_220713\generation_021.npz"
)

print("Saved data:", checkpoint.files)

for key in checkpoint.files:
    print(key, checkpoint[key].shape)