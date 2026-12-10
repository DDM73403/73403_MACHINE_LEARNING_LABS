"""Retraining trigger policy."""
DRIFT_DAYS = 3          # drift alert on 3 consecutive days
MAX_ACC_DROP = 0.05     # or accuracy drop of more than 5 percentage points


def should_retrain(daily_drift_alerts, baseline_acc, current_acc):
    """daily_drift_alerts: one bool per day, oldest first (True = drift alert that day)."""
    recent = daily_drift_alerts[-DRIFT_DAYS:]
    if len(recent) == DRIFT_DAYS and all(recent):
        return True, f"drift alert on {DRIFT_DAYS} consecutive days"
    if baseline_acc - current_acc > MAX_ACC_DROP:
        return True, f"accuracy dropped {baseline_acc - current_acc:.3f} (> {MAX_ACC_DROP})"
    return False, "no trigger"