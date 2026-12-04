import sys, time
sys.path.insert(0, "src")
import numpy as np
import torch
from common import load_cnn

torch.manual_seed(42)
np.random.seed(42)

model = load_cnn("baseline")
x = torch.randn(1, 1, 28, 28)

def one_call():
    t = time.perf_counter()
    with torch.inference_mode():
        model(x)
    return (time.perf_counter() - t) * 1e3  # milliseconds

# 1) cold start: first 10 calls, no warm-up
cold = [one_call() for _ in range(10)]

# 2) warm-up: 10 calls, thrown away
for _ in range(10):
    one_call()

# 3) measurement: 100 timed calls
lat = np.array([one_call() for _ in range(100)])

p50, p95, p99 = np.percentile(lat, [50, 95, 99])
print("cold first call (ms):", round(cold[0], 3))
print("p50 (ms):", round(p50, 3))
print("p95 (ms):", round(p95, 3))
print("p99 (ms):", round(p99, 3))
print("mean (ms):", round(lat.mean(), 3), " std:", round(lat.std(ddof=1), 3))

import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

stats = {"cold_first_call_ms": cold[0], "cold_calls_ms": cold,
         "p50_ms": p50, "p95_ms": p95, "p99_ms": p99,
         "mean_ms": lat.mean(), "std_ms": lat.std(ddof=1)}
with open("results/latency.json", "w") as f:
    json.dump(stats, f, indent=2)
np.savetxt("results/latency_raw.csv", lat, header="latency_ms", comments="")

plt.figure(figsize=(7, 4))
plt.hist(lat, bins=30, color="#4C78A8", edgecolor="white")
for v, n, c in [(p50, "p50", "green"), (p95, "p95", "orange"), (p99, "p99", "red")]:
    plt.axvline(v, color=c, ls="--", label=f"{n} = {v:.3f} ms")
plt.xlabel("Latency per call (ms)")
plt.ylabel("Count")
plt.title("Single-sample latency, 100 calls (PyTorch, CPU)")
plt.legend()
plt.tight_layout()
plt.savefig("figures/latency_hist.png", dpi=150)

plt.figure(figsize=(7, 4))
plt.bar(range(1, 11), cold, color="#E45756")
plt.axhline(p50, color="green", ls="--", label=f"steady-state p50 = {p50:.3f} ms")
plt.xlabel("Call index since process start")
plt.ylabel("Latency (ms)")
plt.title("Cold-start effect: first 10 calls")
plt.legend()
plt.tight_layout()
plt.savefig("figures/cold_start.png", dpi=150)