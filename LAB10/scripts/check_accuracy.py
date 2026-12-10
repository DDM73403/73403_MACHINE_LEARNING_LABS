import numpy as np
from src.model import load_model
from src.preprocess import to_tensor

model = load_model("models/model.pt")
d = np.load("data/test_1000.npz")
preds = model(to_tensor(d["x"] / 255.0)).argmax(1).numpy()
acc = (preds == d["y"]).mean()
print("Accuracy on 1000 fixed images:", acc)
print("Threshold (Lab 8 91.95% - 0.02):", 0.8995)
print("PASS" if acc >= 0.8995 else "FAIL")