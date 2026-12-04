import sys, time, json
sys.path.insert(0, "src")
import numpy as np

runtime, threads = sys.argv[1], int(sys.argv[2])
np.random.seed(42)
x = np.random.randn(1, 1, 28, 28).astype(np.float32)

if runtime == "torch":
    import torch
    from common import load_cnn
    torch.manual_seed(42)
    torch.set_num_threads(threads)
    model = load_cnn("baseline")
    xt = torch.from_numpy(x)
    def call():
        with torch.inference_mode():
            return model(xt).numpy()
else:
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession("models/baseline.onnx", so,
                                providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    def call():
        return sess.run(None, {name: x})[0]

def timed():
    t = time.perf_counter()
    out = call()
    return (time.perf_counter() - t) * 1e3, out

cold, out = timed()                      # cold start
for _ in range(10):                      # warm-up
    call()
lat = np.array([timed()[0] for _ in range(100)])
p50, p95, p99 = np.percentile(lat, [50, 95, 99])

rec = {"runtime": runtime, "threads": threads, "cold_ms": float(cold),
       "p50_ms": float(p50), "p95_ms": float(p95), "p99_ms": float(p99),
       "mean_ms": float(lat.mean()), "std_ms": float(lat.std(ddof=1))}
print(rec)
with open("results/compare_runs.jsonl", "a") as f:
    f.write(json.dumps(rec) + "\n")
np.save(f"results/out_{runtime}.npy", out)