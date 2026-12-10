import hashlib
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

LOG_PATH = Path(os.environ.get("REQUEST_LOG", "logs/requests.jsonl"))
_lock = threading.Lock()


def input_hash(arr: np.ndarray) -> str:
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16]


def log_request(arr: np.ndarray, prediction: int, confidence: float, latency_ms: float) -> None:
    """Append one JSON line per request: time, input hash, prediction, confidence, latency."""
    record = {
        "time": datetime.now(timezone.utc).isoformat(),
        "input_hash": input_hash(arr),
        "prediction": prediction,
        "confidence": round(confidence, 4),
        "latency_ms": round(latency_ms, 3),
        "input_mean": round(float(arr.mean()), 5),   # used later for drift detection
    }
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _lock:
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")