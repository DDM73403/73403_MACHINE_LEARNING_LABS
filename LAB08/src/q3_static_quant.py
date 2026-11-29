"""Task 3 - Post-training STATIC quantization of the Lab 7 baseline.

Weights AND activations become int8. Activation ranges are measured by observers while running a
calibration set: 500 RANDOM training images (seed 0). Two ablations show why the calibration set
must represent real data: only 5 images, and 500 images of a single class.
"""
import torch

from common import (accuracy, calibration_batches, gzip_size_kb, latency_ms, load_cnn, load_data,
                    pick_backend, quantize_static, save_json, size_kb)


def from_indices(Xtr, idx, bs=50):
    for i in range(0, len(idx), bs):
        yield Xtr[idx[i:i + bs]]


def main():
    backend = pick_backend()
    print("quantization backend:", backend)
    data = load_data()
    Xtr, ytr = data[0], data[1]
    fp32 = load_cnn("baseline")

    # main result: 500 random training images
    qm = quantize_static(fp32, calibration_batches(data, n=500, seed=0), backend)
    res = {
        "backend": backend,
        "calibration_images": 500,
        "static_int8": {
            "accuracy_pct": accuracy(qm, data),
            "size_kb": size_kb(qm),

            "size_gzip_kb": gzip_size_kb(qm),
            "latency_b1_ms": latency_ms(qm, bs=1, n=200),
            "latency_b128_ms": latency_ms(qm, bs=128, n=40),
        },
    }
    print("static_int8", {k: round(v, 3) for k, v in res["static_int8"].items()})

    # ablation 1: only 5 calibration images
    tiny = torch.randperm(len(Xtr), generator=torch.Generator().manual_seed(1))[:5]
    q_tiny = quantize_static(fp32, from_indices(Xtr, tiny, bs=5), backend)
    res["ablation_5_images_acc_pct"] = accuracy(q_tiny, data)

    # ablation 2: 500 images, all from ONE class (label 0 = T-shirt/top)
    one_class = torch.where(ytr == 0)[0][:500]
    q_one = quantize_static(fp32, from_indices(Xtr, one_class), backend)
    res["ablation_single_class_acc_pct"] = accuracy(q_one, data)

    print("ablation 5 images      :", round(res["ablation_5_images_acc_pct"], 2))
    print("ablation single class  :", round(res["ablation_single_class_acc_pct"], 2))
    save_json(res, "q3_static.json")
    print("saved results/q3_static.json")


if __name__ == "__main__":
    main()