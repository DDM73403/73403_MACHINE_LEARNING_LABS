"""Task 4 - Export the FP32 baseline to ONNX, validate against PyTorch (tolerance 1e-4),
and time it in ONNX Runtime."""
import time

import numpy as np
import onnx
import onnxruntime as ort
import torch

from common import MODELS, accuracy, latency_ms, load_cnn, load_data, save_json


def export(model, path):
    dummy = torch.randn(1, 1, 28, 28)
    kw = dict(input_names=["input"], output_names=["logits"],
              dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}})
    try:  # classic TorchScript-based exporter
        torch.onnx.export(model, dummy, str(path), dynamo=False, opset_version=17, **kw)
    except Exception as e:
        print(f"TorchScript exporter failed ({type(e).__name__}); trying the default exporter")
        torch.onnx.export(model, (dummy,), str(path), **kw)


def ort_latency(sess, bs, n):
    x = np.random.randn(bs, 1, 28, 28).astype(np.float32)
    for _ in range(30):
        sess.run(None, {"input": x})
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        sess.run(None, {"input": x})
        ts.append(time.perf_counter() - t)

    return float(np.median(ts) * 1e3)


def main():
    model = load_cnn("baseline").eval()
    data = load_data()
    path = MODELS / "baseline.onnx"
    export(model, path)
    onnx.checker.check_model(onnx.load(str(path)))
    print("onnx.checker passed, file:", path)

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])

    # numerical agreement on all 10,000 test images
    Xte, yte = data[2], data[3]
    max_diff, correct = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(Xte), 1000):
            xb = Xte[i:i + 1000]
            ref = model(xb).numpy()
            out = sess.run(None, {"input": xb.numpy()})[0]
            max_diff = max(max_diff, float(np.abs(ref - out).max()))
            correct += int((out.argmax(1) == yte[i:i + 1000].numpy()).sum())
    ort_acc = 100.0 * correct / len(Xte)
    ok = max_diff < 1e-4
    print(f"max |PyTorch - ONNX Runtime| over test set logits = {max_diff:.3e}  (tolerance 1e-4) -> {'PASS' if ok else 'FAIL'}")
    print(f"ONNX Runtime test accuracy = {ort_acc:.2f}%  (PyTorch: {accuracy(model, data):.2f}%)")

    res = {
        "opset": 17,

        "onnxruntime_version": ort.__version__,
        "max_abs_diff": max_diff,
        "tolerance": 1e-4,
        "passes": bool(ok),
        "ort_accuracy_pct": ort_acc,
        "onnx_size_kb": path.stat().st_size / 1024,
        "ort_latency_b1_ms": ort_latency(sess, 1, 200),
        "ort_latency_b128_ms": ort_latency(sess, 128, 40),
        "torch_latency_b1_ms": latency_ms(model, bs=1, n=200),
        "torch_latency_b128_ms": latency_ms(model, bs=128, n=40),
    }
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()})
    save_json(res, "q4_onnx.json")
    print("saved results/q4_onnx.json")


if __name__ == "__main__":
    main()