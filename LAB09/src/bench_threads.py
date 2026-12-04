import sys, time, json
sys.path.insert(0, "src")
import numpy as np
import torch
from common import load_cnn

torch.manual_seed(42)
model = load_cnn("baseline")
BS = 64
x = torch.randn(BS, 1, 28, 28)

rows = []
for th in [1, 2, 4, 8, 16]:
    torch.set_num_threads(th)
    with torch.inference_mode():
        for _ in range(10):          # warm-up
            model(x)
        ts = []
        for _ in range(100):         # timed
            t = time.perf_counter()
            model(x)
            ts.append(time.perf_counter() - t)
    ts = np.array(ts) * 1e3
    p50, p95 = np.percentile(ts, [50, 95])
    thr = BS / (p50 / 1e3)
    rows.append({"threads": th, "p50_ms": p50, "p95_ms": p95, "throughput": thr})

base = rows[0]["p50_ms"]
for r in rows:
    r["speedup"] = base / r["p50_ms"]
    r["efficiency"] = r["speedup"] / r["threads"]
    print(f"threads {r['threads']:2d}  p50 {r['p50_ms']:7.3f} ms  p95 {r['p95_ms']:7.3f} ms  "
          f"{r['throughput']:8.0f} samples/s  speedup {r['speedup']:.2f}x  eff {r['efficiency']:.2f}")

with open("results/threads.json", "w") as f:
    json.dump(rows, f, indent=2)