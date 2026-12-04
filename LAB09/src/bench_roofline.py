import time, json
import numpy as np
import torch

torch.manual_seed(42)
print("torch threads:", torch.get_num_threads())

def timeit(fn, warm=10, reps=100):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts))   # seconds

rows = []
# --- matrix multiplications (float32) ---
for n in [128, 256, 512, 1024, 2048]:
    a = torch.randn(n, n)
    b = torch.randn(n, n)
    c = torch.empty(n, n)
    t = timeit(lambda: torch.mm(a, b, out=c))
    gflops = 2 * n**3 / t / 1e9
    ai = (2 * n**3) / (3 * 4 * n**2)       # FLOP per byte, ideal traffic
    rows.append({"kind": "matmul", "n": n, "time_s": t, "gflops": gflops, "ai": ai})
    print(f"matmul n={n:5d}  {t*1e3:9.3f} ms  {gflops:8.1f} GFLOP/s  AI={ai:6.1f} FLOP/B")

# --- element-wise add (memory-bound candidate) ---
N = 2**25                                   # 33.5M floats = 134 MB per array
a = torch.randn(N)
b = torch.randn(N)
c = torch.empty(N)
t = timeit(lambda: torch.add(a, b, out=c), reps=50)
gbs = 3 * 4 * N / t / 1e9
gflops_add = N / t / 1e9                    # 1 FLOP per element
rows.append({"kind": "add", "N": N, "time_s": t, "gbs": gbs,
             "gflops": gflops_add, "ai": N / (12 * N)})
print(f"add N={N}  {t*1e3:9.3f} ms  {gbs:6.1f} GB/s  {gflops_add:6.2f} GFLOP/s  AI={1/12:.3f} FLOP/B")

with open("results/roofline.json", "w") as f:
    json.dump(rows, f, indent=2)