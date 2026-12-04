import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PEAK_GFLOPS = 512.0     # 8 cores x 2.0 GHz x 32 FLOP/cycle (base clock)
PEAK_GBS = 51.2         # 3200 MT/s x 8 B x 2 channels

rows = json.load(open("results/roofline.json"))
ai = np.logspace(-2, 3, 200)
roof = np.minimum(PEAK_GFLOPS, PEAK_GBS * ai)

plt.figure(figsize=(7, 5))
plt.loglog(ai, roof, "k-", label="roofline (theoretical)")
plt.axvline(PEAK_GFLOPS / PEAK_GBS, color="gray", ls=":", label="ridge = 10 FLOP/B")
for r in rows:
    if r["kind"] == "matmul":
        plt.loglog(r["ai"], r["gflops"], "o", color="#4C78A8")
        plt.annotate(f"n={r['n']}", (r["ai"], r["gflops"]), textcoords="offset points", xytext=(5, -12))
    else:
        plt.loglog(r["ai"], r["gflops"], "s", color="#E45756")
        plt.annotate("add", (r["ai"], r["gflops"]), textcoords="offset points", xytext=(5, -12))
plt.xlabel("Arithmetic intensity (FLOP/byte)")
plt.ylabel("Achieved GFLOP/s")
plt.title("Roofline: Ryzen 7 7730U (8 threads, FP32)")
plt.legend()
plt.grid(True, which="both", alpha=0.3)
plt.tight_layout()
plt.savefig("figures/roofline.png", dpi=150)