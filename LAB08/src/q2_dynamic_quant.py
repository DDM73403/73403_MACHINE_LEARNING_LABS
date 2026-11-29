"""Task 2 - Post-training DYNAMIC quantization of the Lab 7 baseline.

Weights of nn.Linear layers become int8; activations are quantized on the fly.
Conv2d layers are NOT converted by quantize_dynamic, but in this CNN fc1 holds ~90% of the parameters.
"""
from common import (accuracy, gzip_size_kb, latency_ms, load_cnn, load_data, pick_backend,
                    quantize_dynamic, save_json, size_kb)


def measure(m, data):
    return {
        "accuracy_pct": accuracy(m, data),
        "size_kb": size_kb(m),
        "size_gzip_kb": gzip_size_kb(m),
        "latency_b1_ms": latency_ms(m, bs=1, n=200),
        "latency_b128_ms": latency_ms(m, bs=128, n=40),
    }


def main():
    backend = pick_backend()
    print("quantization backend:", backend)
    data = load_data()
    fp32 = load_cnn("baseline")
    dyn = quantize_dynamic(fp32)
    print(dyn)

    res = {"backend": backend, "fp32_baseline": measure(fp32, data), "dynamic_int8": measure(dyn, data)}
    for k in ("fp32_baseline", "dynamic_int8"):
        print(k, {a: round(b, 3) for a, b in res[k].items()})
    save_json(res, "q2_dynamic.json")
    print("saved results/q2_dynamic.json")


if __name__ == "__main__":
    main()