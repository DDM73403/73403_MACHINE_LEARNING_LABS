import numpy as np
import torch

from src.model import load_model
from src.preprocess import to_tensor

LAB8_ACCURACY = 0.9195              # Lab 8 baseline (results/variants.md)
THRESHOLD = 0.99    # DELIBERATE FAILURE for CI demo


def test_accuracy_on_fixed_1000_images():
    model = load_model("models/model.pt")
    d = np.load("data/test_1000.npz")
    with torch.no_grad():
        preds = model(to_tensor(d["x"] / 255.0)).argmax(1).numpy()
    acc = float((preds == d["y"]).mean())
    print(f"\nRegression accuracy = {acc:.4f} (threshold {THRESHOLD:.4f})")
    assert acc >= THRESHOLD, f"Accuracy {acc:.4f} dropped below threshold {THRESHOLD:.4f}"