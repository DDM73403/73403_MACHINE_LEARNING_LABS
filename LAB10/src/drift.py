"""Drift detection: compare recent inputs with the training reference."""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

REFERENCE_PATH = Path("data/reference_means.npy")   # training images, mean brightness
DRIFT_LOG = Path("logs/drift.jsonl")
KS_P_THRESHOLD = 0.01     # alert if KS p-value < 0.01
PSI_THRESHOLD = 0.2       # alert if PSI > 0.2


def psi(reference, current, bins=10):
    """Population Stability Index using reference-quantile bins."""
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    ref = np.histogram(reference, edges)[0] / len(reference)
    cur = np.histogram(current, edges)[0] / len(current)
    ref, cur = np.clip(ref, 1e-6, None), np.clip(cur, 1e-6, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def load_recent_means(log_path, n=200):
    """Read the input_mean of the last n requests from logs/requests.jsonl."""
    lines = Path(log_path).read_text(encoding="utf-8").strip().splitlines()[-n:]
    return np.array([json.loads(line)["input_mean"] for line in lines])


def check_drift(current, reference=None, log_path=DRIFT_LOG):
    """Run KS test + PSI, append the result to the drift log, return it."""
    if reference is None:
        reference = np.load(REFERENCE_PATH)
    stat, p_value = ks_2samp(reference, current)
    psi_value = psi(reference, current)
    alert = bool(p_value < KS_P_THRESHOLD or psi_value > PSI_THRESHOLD)
    result = {
        "time": datetime.now(timezone.utc).isoformat(),
        "level": "ALERT" if alert else "OK",
        "n_recent": int(len(current)),
        "ks_stat": round(float(stat), 4),
        "ks_p_value": float(f"{p_value:.3e}"),
        "psi": round(psi_value, 4),
        "alert": alert,
    }
    if alert:
        result["message"] = (f"DRIFT ALERT: KS p={p_value:.2e} (<{KS_P_THRESHOLD}) "
                             f"or PSI={psi_value:.3f} (>{PSI_THRESHOLD})")
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(result) + "\n")
    return result