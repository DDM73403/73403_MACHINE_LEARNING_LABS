import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = json.load(open("results/threads.json"))
th  = [r["threads"] for r in rows]
spd = [r["speedup"] for r in rows]
eff = [r["efficiency"] for r in rows]

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(th, spd, "o-", label="measured")
ax[0].plot(th, th, "k--", label="ideal (linear)")
ax[0].axvline(8, color="gray", ls=":", label="8 physical cores")
ax[0].set_xlabel("Threads")
ax[0].set_ylabel("Speedup vs 1 thread")
ax[0].set_title("Thread scaling (batch 64)")
ax[0].legend()
ax[1].plot(th, eff, "o-", color="#E45756")
ax[1].set_xlabel("Threads")
ax[1].set_ylabel("Parallel efficiency")
ax[1].set_ylim(0, 1.05)
ax[1].set_title("Efficiency = speedup / threads")
plt.tight_layout()
plt.savefig("figures/thread_scaling.png", dpi=150)