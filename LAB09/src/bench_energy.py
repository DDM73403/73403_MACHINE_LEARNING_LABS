import sys, time, json
sys.path.insert(0, "src")
import numpy as np
import torch
import torch.nn.functional as F
from codecarbon import OfflineEmissionsTracker
from common import CNN, load_data, batches, seed_all

seed_all(42)
Xtr, ytr, Xte, yte = load_data()

def tracked(name, fn):
    tr = OfflineEmissionsTracker(country_iso_code="POL", project_name=name,
                                 output_dir="results", measure_power_secs=1,
                                 log_level="error")
    tr.start()
    t0 = time.perf_counter()
    n = fn()
    secs = time.perf_counter() - t0
    kg = tr.stop()
    kwh = tr.final_emissions_data.energy_consumed
    out = {"name": name, "seconds": secs, "samples": n, "energy_kwh": kwh, "co2_kg": kg,
           "joules_per_sample": kwh * 3.6e6 / n}
    print(out)
    return out

model = CNN()

def train_one_epoch():
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for xb, yb in batches(Xtr, ytr, 128, True):
        opt.zero_grad()
        F.cross_entropy(model(xb), yb).backward()
        opt.step()
    return len(Xtr)

def inference_run():
    model.eval()
    n = 0
    with torch.inference_mode():
        for _ in range(20):                       # 20 passes over the 10k test set
            for xb, _ in batches(Xte, yte, 64, False):
                model(xb)
                n += len(xb)
    return n

res = [tracked("training_1_epoch", train_one_epoch),
       tracked("inference_200k_samples", inference_run)]
with open("results/energy.json", "w") as f:
    json.dump(res, f, indent=2)