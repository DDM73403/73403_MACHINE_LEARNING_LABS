import sys, time, json
sys.path.insert(0, "src")
import numpy as np
import torch
from common import load_cnn

torch.manual_seed(42)
model = load_cnn("baseline")

BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64, 128]
rows = []
for bs in BATCH_SIZES:
    x = torch.randn(bs, 1, 28, 28)
    with torch.inference_mode():
        for _ in range(10):          # warm-up
            model(x)
        ts = []
        for _ in range(100):         # timed
            t = time.perf_counter()
            model(x)
            ts.append(time.perf_counter() - t)
    ts = np.array(ts) * 1e3          # ms
    p50, p95 = np.percentile(ts, [50, 95])
    thr = bs / (p50 / 1e3)           # samples per second
    rows.append({"batch": bs, "p50_ms": p50, "p95_ms": p95, "throughput": thr})
    print(f"batch {bs:4d}  p50 {p50:8.3f} ms  p95 {p95:8.3f} ms  {thr:10.0f} samples/s")

with open("results/batch.json", "w") as f:
    json.dump(rows, f, indent=2)