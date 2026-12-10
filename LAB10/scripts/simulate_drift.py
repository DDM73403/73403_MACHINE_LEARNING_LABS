"""Drift demo: normal traffic -> no alert; shifted traffic -> ALERT in logs/drift.jsonl."""
import numpy as np
from fastapi.testclient import TestClient

from src.app import app
from src.drift import check_drift, load_recent_means
from src.monitoring import LOG_PATH
from src.retrain_policy import should_retrain

N = 200
LAB8_ACC = 0.9195
d = np.load("data/test_1000.npz")
labels = d["y"][:N]
normal = d["x"][:N] / 255.0
shifted = np.clip(normal + 0.3, 0.0, 1.0)   # simulated drift: brighter images (new camera/lighting)


print(f"Request log: {LOG_PATH}")
daily_alerts = []
with TestClient(app) as client:
    for phase, images in (("NORMAL", normal), ("SHIFTED", shifted)):
        preds = []
        for img in images:
            r = client.post("/predict", json={"image": img.tolist()})
            assert r.status_code == 200
            preds.append(r.json()["prediction"])
        acc = float((np.array(preds) == labels).mean())
        result = check_drift(load_recent_means(LOG_PATH, N))
        daily_alerts.append(result["alert"])
        print(f"{phase:8s} | accuracy={acc:.3f} | KS p={result['ks_p_value']:.2e} "
              f"| PSI={result['psi']:.3f} | {result['level']}")
        if result["alert"]:
            print("   ", result["message"])


retrain, reason = should_retrain(daily_alerts, LAB8_ACC, acc)
print(f"Retrain? {retrain} ({reason})")
print("Drift checks written to logs/drift.jsonl")