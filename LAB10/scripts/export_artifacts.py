"""Save 1000 fixed test images (regression test) and a training reference (drift)."""
import numpy as np
from torchvision import datasets

SEED = 42
test = datasets.FashionMNIST("data/raw", train=False, download=True)
train = datasets.FashionMNIST("data/raw", train=True, download=True)
rng = np.random.default_rng(SEED)

idx = rng.choice(len(test), size=1000, replace=False)
np.savez_compressed("data/test_1000.npz",
                    x=test.data.numpy()[idx],          # uint8 (1000, 28, 28)
                    y=test.targets.numpy()[idx])

ridx = rng.choice(len(train), size=5000, replace=False)
ref = train.data.numpy()[ridx].astype(np.float32) / 255.0
np.save("data/reference_means.npy", ref.mean(axis=(1, 2)))   # per-image mean brightness

print("Saved data/test_1000.npz and data/reference_means.npy")