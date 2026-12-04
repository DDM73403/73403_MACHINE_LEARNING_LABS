"""Shared helpers for Lab 8 (Fashion-MNIST CNN from Lab 7)."""
import copy
import io
import gzip
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

DEV = "cpu"  # quantized PyTorch models run on CPU only
ROOT = Path(__file__).resolve().parents[1]
MODELS, RESULTS = ROOT / "models", ROOT / "results"
for d in (MODELS, RESULTS):
    d.mkdir(parents=True, exist_ok=True)


def seed_all(s):
    torch.manual_seed(s)
    np.random.seed(s)


def load_data():
    root = str(ROOT / "data")
    tr = datasets.FashionMNIST(root, train=True, download=True)
    te = datasets.FashionMNIST(root, train=False, download=True)
    f = lambda d: ((d.data.float() / 255 - 0.2860) / 0.3530).unsqueeze(1)

    return f(tr), tr.targets, f(te), te.targets


def batches(X, y, bs, shuffle):
    idx = torch.randperm(len(X)) if shuffle else torch.arange(len(X))
    for i in range(0, len(X), bs):
        j = idx[i:i + bs]
        yield X[j], y[j]


class CNN(nn.Module):
    """Same architecture as Lab 7. Baseline: c=(32,64,128), h=768."""
    def __init__(s, c=(32, 64, 128), h=768):
        super().__init__()
        s.c, s.h = tuple(c), h
        s.conv1 = nn.Conv2d(1, c[0], 3, padding=1)
        s.conv2 = nn.Conv2d(c[0], c[1], 3, padding=1)
        s.conv3 = nn.Conv2d(c[1], c[2], 3, padding=1)
        s.fc1 = nn.Linear(c[2] * 9, h)   # 28 -> 14 -> 7 -> 3
        s.fc2 = nn.Linear(h, 10)

    def forward(s, x):
        for conv in (s.conv1, s.conv2, s.conv3):
            x = F.max_pool2d(F.relu(conv(x)), 2)
        return s.fc2(F.relu(s.fc1(x.flatten(1))))


def load_cnn(name, c=(32, 64, 128), h=768):
    """Load models/<name>.pt. Handles both a plain state_dict and the Lab 7 format
    {'c': ..., 'h': ..., 'state': ...} where the architecture is stored in the file."""
    ck = torch.load(MODELS / f"{name}.pt", map_location="cpu")
    if isinstance(ck, dict) and "state" in ck:
        c, h, state = ck.get("c", c), ck.get("h", h), ck["state"]
    else:
        state = ck
    m = CNN(tuple(c), h)
    m.load_state_dict(state)
    return m.eval()



@torch.no_grad()
def accuracy(m, data):
    _, _, X, y = data
    m.eval()
    c = 0
    for xb, yb in batches(X, y, 1000, False):
        c += (m(xb).argmax(1) == yb).sum().item()
    return 100.0 * c / len(X)


def size_kb(m):
    """Serialized state_dict size in KB (works for float and quantized models)."""
    buf = io.BytesIO()
    torch.save(m.state_dict(), buf)
    return len(buf.getvalue()) / 1024


def gzip_size_kb(m):
    buf = io.BytesIO()
    torch.save(m.state_dict(), buf)
    return len(gzip.compress(buf.getvalue(), compresslevel=6)) / 1024


def latency_ms(m, bs=1, n=200, threads=1):
    """Median latency in ms, single thread, after warm-up (same method as Lab 7)."""
    torch.set_num_threads(threads)
    m = copy.deepcopy(m).cpu().eval()
    x = torch.randn(bs, 1, 28, 28)
    with torch.no_grad():
        for _ in range(30):

            m(x)
        ts = []
        for _ in range(n):
            t = time.perf_counter()
            m(x)
            ts.append(time.perf_counter() - t)
    return float(np.median(ts) * 1e3)


# ---------------- quantization helpers ----------------
def pick_backend():
    """fbgemm for Intel/AMD, qnnpack for Apple Silicon / ARM."""
    arm = platform.machine().lower() in ("arm64", "aarch64")
    backend = "qnnpack" if arm else "fbgemm"
    if backend not in torch.backends.quantized.supported_engines:
        backend = [e for e in torch.backends.quantized.supported_engines if e != "none"][0]
    torch.backends.quantized.engine = backend
    return backend


def quantize_dynamic(model):
    """Post-training dynamic quantization: Linear layers -> int8 weights."""
    return torch.ao.quantization.quantize_dynamic(
        copy.deepcopy(model).eval(), {nn.Linear}, dtype=torch.qint8)


def calibration_batches(data, n=500, seed=0, bs=50):
    """n RANDOM training images (fixed seed)."""
    Xtr = data[0]
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(Xtr), generator=g)[:n]
    for i in range(0, n, bs):

        yield Xtr[idx[i:i + bs]]


def quantize_static(model, calib_batches, backend):
    """Post-training static quantization, calibrated on the given batches."""
    torch.backends.quantized.engine = backend
    m = torch.ao.quantization.QuantWrapper(copy.deepcopy(model).eval())
    m.qconfig = torch.ao.quantization.get_default_qconfig(backend)
    torch.ao.quantization.prepare(m, inplace=True)
    with torch.no_grad():
        for xb in calib_batches:
            m(xb)
    torch.ao.quantization.convert(m, inplace=True)
    return m.eval()


def save_json(obj, name):
    with open(RESULTS / name, "w") as f:
        json.dump(obj, f, indent=2)