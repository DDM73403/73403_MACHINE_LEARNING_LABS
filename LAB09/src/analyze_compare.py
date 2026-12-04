import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

runs = [json.loads(l) for l in open("results/compare_runs.jsonl")]
p50 = {rt: np.array([r["p50_ms"] for r in runs if r["runtime"] == rt])
       for rt in ("torch", "onnx")}

summary = {}
for rt, v in p50.items():
    summary[rt] = {"runs": len(v), "mean_of_p50": v.mean(),
                   "std_of_p50": v.std(ddof=1), "min": v.min(), "max": v.max()}
    print(rt, {k: round(float(x), 4) for k, x in summary[rt].items()})

t, o = p50["torch"], p50["onnx"]
diff = t.mean() - o.mean()
se = np.sqrt(t.var(ddof=1) / len(t) + o.var(ddof=1) / len(o))
print("speedup (torch/onnx):", round(t.mean() / o.mean(), 2))
print("difference of means (ms):", round(diff, 4))
print("run-to-run std: torch", round(t.std(ddof=1), 4), " onnx", round(o.std(ddof=1), 4))
print("Welch t:", round(diff / se, 1))
print("ranges overlap:", not (t.min() > o.max() or o.min() > t.max()))

a, b = np.load("results/out_torch.npy"), np.load("results/out_onnx.npy")
print("max |logit diff|:", float(np.abs(a - b).max()),
      " same argmax:", int(a.argmax()) == int(b.argmax()))

json.dump({k: {kk: float(vv) for kk, vv in s.items()} for k, s in summary.items()},
          open("results/compare_summary.json", "w"), indent=2)

plt.figure(figsize=(6, 4))
for i, (rt, v) in enumerate(p50.items()):
    plt.plot([i] * len(v), v, "o", alpha=0.7)
    plt.hlines(v.mean(), i - 0.2, i + 0.2, color="k")
plt.xticks([0, 1], ["PyTorch", "ONNX Runtime"])
plt.ylabel("p50 latency per run (ms)")
plt.title("5 independent runs, 1 thread, batch 1")
plt.ylim(bottom=0)
plt.tight_layout()
plt.savefig("figures/compare_runs.png", dpi=150)