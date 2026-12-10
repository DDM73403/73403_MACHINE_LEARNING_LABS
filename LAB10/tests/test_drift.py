import json

import numpy as np

from src.drift import check_drift, psi
from src.retrain_policy import should_retrain

rng = np.random.default_rng(0)
REF = rng.normal(0.29, 0.08, 5000)        # stand-in for training brightness


def test_no_alert_on_same_distribution(tmp_path):
    current = rng.normal(0.29, 0.08, 200)
    result = check_drift(current, reference=REF, log_path=tmp_path / "drift.jsonl")
    assert result["alert"] is False
    assert result["psi"] < 0.2



def test_alert_on_shifted_inputs(tmp_path):
    log = tmp_path / "drift.jsonl"
    current = rng.normal(0.29, 0.08, 200) + 0.3          # simulated brightness shift
    result = check_drift(current, reference=REF, log_path=log)
    assert result["alert"] is True
    assert result["ks_p_value"] < 0.01 and result["psi"] > 0.2
    assert json.loads(log.read_text().splitlines()[-1])["level"] == "ALERT"


def test_psi_zero_for_identical():
    assert psi(REF, REF) < 1e-6


def test_retrain_after_three_drift_days():

    assert should_retrain([True, True, True], 0.92, 0.92)[0] is True
    assert should_retrain([True, False, True], 0.92, 0.92)[0] is False


def test_retrain_on_accuracy_drop():
    assert should_retrain([False], 0.927, 0.86)[0] is True     # drop 0.067
    assert should_retrain([False], 0.927, 0.90)[0] is False    # drop 0.027