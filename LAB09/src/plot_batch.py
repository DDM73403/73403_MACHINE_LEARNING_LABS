import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = json.load(open("results/batch.json"))
bs  = [r["batch"] for r in rows]
p50 = [r["p50_ms"] for r in rows]
thr = [r["throughput"] for r in rows]

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(bs, p50, "o-")
ax[0].set_xscale("log", base=2)
ax[0].set_xlabel("Batch size")
ax[0].set_ylabel("p50 latency per batch (ms)")
ax[0].set_title("Latency vs batch size")
ax[1].plot(bs, thr, "o-", color="#E45756")
ax[1].set_xscale("log", base=2)
ax[1].set_xlabel("Batch size")
ax[1].set_ylabel("Throughput (samples/s)")
ax[1].set_title("Throughput vs batch size")
plt.tight_layout()
plt.savefig("figures/batch_scaling.png", dpi=150)