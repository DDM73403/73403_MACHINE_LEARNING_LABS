import numpy as np
import torch

# Same normalisation as Lab 8 training (Fashion-MNIST)
MEAN, STD = 0.2860, 0.3530


class InputError(ValueError):
    pass


def validate_image(image) -> np.ndarray:
    """Input schema: 28x28 grayscale, float32, values in [0, 1]."""
    try:
        arr = np.asarray(image, dtype=np.float32)
    except (ValueError, TypeError):
        raise InputError("Image must be a 28x28 list of numbers")
    if arr.shape != (28, 28):
        raise InputError(f"Expected shape (28, 28), got {arr.shape}")
    if not np.isfinite(arr).all():
        raise InputError("Image contains NaN or infinite values")
    if arr.min() < 0.0 or arr.max() > 1.0:
        raise InputError("Pixel values must be in [0, 1]")
    return arr


def to_tensor(arr: np.ndarray) -> torch.Tensor:
    """(28,28) or (N,28,28) in [0,1] -> normalised tensor (N,1,28,28)."""
    arr = (np.asarray(arr, dtype=np.float32) - MEAN) / STD
    return torch.from_numpy(arr).reshape(-1, 1, 28, 28)