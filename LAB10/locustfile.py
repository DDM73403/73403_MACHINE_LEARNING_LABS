import random

import numpy as np
from locust import HttpUser, constant, task

# 200 real Fashion-MNIST test images, already scaled to [0, 1]
_d = np.load("data/test_1000.npz")
IMAGES = [(x / 255.0).tolist() for x in _d["x"][:200]]


class InferenceUser(HttpUser):
    wait_time = constant(0)          # each user sends requests back-to-back

    @task
    def predict(self):
        self.client.post("/predict", json={"image": random.choice(IMAGES)})