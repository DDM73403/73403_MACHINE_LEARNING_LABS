"""Task 1 - Manual symmetric quantization of one weight tensor.

scale = max(|W|) / qmax, zero_point = 0, q = clip(round(W/scale), -qmax, qmax)
qmax = 2^(bits-1) - 1  ->  127 (int8), 7 (4-bit), 1 (2-bit: levels -1, 0, +1)
Per-tensor: one scale for the whole tensor. Per-channel: one scale per output channel.
"""
import argparse

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RESULTS, load_cnn, save_json


def quantize_symmetric(w, bits, per_channel):
    qmax = 2 ** (bits - 1) - 1
    if per_channel:
        m = np.abs(w.reshape(w.shape[0], -1)).max(axis=1)
        scale = (m / qmax).reshape((-1,) + (1,) * (w.ndim - 1))
    else:
        scale = np.abs(w).max() / qmax
    scale = np.maximum(scale, 1e-12)
    q = np.clip(np.round(w / scale), -qmax, qmax).astype(np.int8)
    return q, scale


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--model", default="baseline")
    ap.add_argument("--layer", default="conv3.weight")
    args = ap.parse_args()

    model = load_cnn(args.model)
    w = dict(model.named_parameters())[args.layer].detach().numpy().astype(np.float32)
    print(f"model={args.model} layer={args.layer} shape={w.shape} max|W|={np.abs(w).max():.5f}")

    rows = []
    for bits in (8, 4, 2):
        for pc in (False, True):
            q, s = quantize_symmetric(w, bits, pc)
            w_hat = q.astype(np.float32) * s
            err = w - w_hat
            mse = float(np.mean(err ** 2))
            rows.append({
                "bits": bits,
                "granularity": "per-channel" if pc else "per-tensor",
                "levels_used": int(np.unique(q).size),
                "mse": mse,
                "max_abs_err": float(np.abs(err).max()),
                "sqnr_db": float(10 * np.log10(np.mean(w ** 2) / mse)),
            })
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "q1_manual_quant.csv", index=False)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3e}"))

    ratios = {}
    for bits in (8, 4, 2):
        pt = df[(df.bits == bits) & (df.granularity == "per-tensor")].mse.iloc[0]
        pc = df[(df.bits == bits) & (df.granularity == "per-channel")].mse.iloc[0]
        ratios[bits] = float(pt / pc)

    print("per-tensor MSE / per-channel MSE:", {k: round(v, 2) for k, v in ratios.items()})
    save_json({"model": args.model, "layer": args.layer, "shape": list(w.shape),
               "mse_ratio_pertensor_over_perchannel": ratios}, "q1_summary.json")

    fig, ax = plt.subplots(figsize=(5, 3.5))
    for g, mk in (("per-tensor", "o-"), ("per-channel", "s--")):
        d = df[df.granularity == g].sort_values("bits")
        ax.semilogy(d.bits, d.mse, mk, label=g)
    ax.set_xlabel("bit width")
    ax.set_ylabel("MSE (log scale)")
    ax.set_xticks([2, 4, 8])
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_title(f"{args.layer}: quantization error vs bits")
    fig.tight_layout()
    fig.savefig(RESULTS / "q1_mse_vs_bits.png", dpi=150)
    print("saved results/q1_manual_quant.csv and results/q1_mse_vs_bits.png")


if __name__ == "__main__":
    main()