import httpx
import numpy as np

URL = "http://127.0.0.1:8000"
d = np.load("data/test_1000.npz")

print("HEALTH:", httpx.get(f"{URL}/health").json())

img = (d["x"][0] / 255.0).tolist()
r = httpx.post(f"{URL}/predict", json={"image": img})
print("GOOD  :", r.status_code, "pred =", r.json()["prediction"], "| true =", int(d["y"][0]),
      "| conf =", round(r.json()["confidence"], 3))

r = httpx.post(f"{URL}/predict", json={"image": [[0.5] * 28] * 27})
print("SHAPE :", r.status_code, r.json())

r = httpx.post(f"{URL}/predict", json={"image": [[2.0] * 28] * 28})
print("RANGE :", r.status_code, r.json())

r = httpx.post(f"{URL}/predict", json={"wrong": 1})
print("BODY  :", r.status_code, r.json())