"""Task 5 - Compare baseline, pruned, distilled, dynamic quant, static quant,
pruned+quant, distilled+quant (plus extra rows for 90% unstructured pruning).

pruned    = Lab 7 structured 50% (16/32/64 filters)
distilled = Lab 7 student_kd (8/16/32 filters, hidden 320)
All static quantization uses the same 500 random training images and the same backend.
"""
import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import (RESULTS, accuracy, calibration_batches, gzip_size_kb, latency_ms, load_cnn,
                    load_data, pick_backend, quantize_dynamic, quantize_static, size_kb)


def main():
    backend = pick_backend()
    print("quantization backend:", backend)
    data = load_data()

    base = load_cnn("baseline")
    pruned = load_cnn("structured_0.5", c=(16, 32, 64), h=768)
    student = load_cnn("student_kd", c=(8, 16, 32), h=320)
    glob90 = load_cnn("global_0.9")

    sq = lambda m: quantize_static(m, calibration_batches(data, n=500, seed=0), backend)
    variants = [
        ("baseline", base, "float"),
        ("pruned (structured 50%)", pruned, "float"),
        ("distilled (student)", student, "float"),
        ("dynamic quant", quantize_dynamic(base), "quant"),
        ("static quant", sq(base), "quant"),
        ("pruned+quant", sq(pruned), "quant"),
        ("distilled+quant", sq(student), "quant"),
        ("EXTRA: global 90% pruned", glob90, "float"),
        ("EXTRA: global 90% + quant", sq(glob90), "quant"),
    ]

    rows = []
    for name, m, kind in variants:
        row = {
            "variant": name,
            "kind": kind,
            "accuracy_pct": accuracy(m, data),
            "size_kb": size_kb(m),
            "size_gzip_kb": gzip_size_kb(m),
            "latency_b1_ms": latency_ms(m, bs=1, n=200),
            "latency_b128_ms": latency_ms(m, bs=128, n=40),
        }
        rows.append(row)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})

    df = pd.DataFrame(rows)
    df["backend"] = backend
    df.to_csv(RESULTS / "variants.csv", index=False)
    try:
        (RESULTS / "variants.md").write_text(df.to_markdown(index=False, floatfmt=".2f"))
    except Exception as e:
        print("markdown table skipped:", e)
    print("\n", df.drop(columns=["kind", "backend"]).to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    # plots: accuracy vs latency (b1, b128) and accuracy vs size
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    panels = [("latency_b1_ms", "Median latency, batch 1 (ms)"),
              ("latency_b128_ms", "Median latency, batch 128 (ms)"),
              ("size_kb", "Model size (KB)")]
    for ax, (col, label) in zip(axes, panels):
        for _, r in df.iterrows():
            mk = "s" if r.kind == "quant" else "o"
            ax.scatter(r[col], r.accuracy_pct, marker=mk, s=60)
            ax.annotate(r.variant.replace("EXTRA: ", "+"), (r[col], r.accuracy_pct),
                        textcoords="offset points", xytext=(5, 4), fontsize=7)
        ax.set_xlabel(label)
        ax.set_ylabel("Test accuracy (%)")
        ax.grid(alpha=0.3)
    fig.suptitle("Accuracy trade-offs (circle = float, square = int8)")
    fig.tight_layout()
    fig.savefig(RESULTS / "accuracy_vs_latency_size.png", dpi=150)
    print("saved results/variants.csv, variants.md, accuracy_vs_latency_size.png")


if __name__ == "__main__":
    main()