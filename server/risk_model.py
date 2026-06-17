import os
import numpy as np
import joblib

# Default heuristic weights (used when model unavailable)
WEIGHTS = {
    "cpu": 0.2,
    "activity": 0.4,
    "timezone": 0.2,
    "ip_change": 0.2
}

def compute_risk(summary, baseline, model=None, weights=None):
    """
    Compute risk dynamically:
    1. If an ML model is provided, use it for prediction.
    2. Otherwise, fallback to weighted heuristic.
    """
    weights = weights or WEIGHTS

    # ---------- ML Model ----------
    if model:
        try:
            # Only include features that the model expects
            X = {k: float(summary.get(k, 0)) for k in model.feature_names_in_}
            X_input = np.array([list(X.values())])
            risk_score = float(model.predict(X_input)[0])
            return np.clip(risk_score, 0, 1)
        except Exception as e:
            print(f"⚠️ ML model prediction failed: {e}")

    # ---------- Fallback Heuristic ----------
    score = 0.0
    activity = float(summary.get("activity", 0))
    cpu = float(summary.get("cpu", 0))
    ip = summary.get("ip", "")
    tz = summary.get("tz", "")

    if baseline:
        mean = baseline.get("mean_activity", 0)
        std = baseline.get("std_activity", 1)
        deviation = abs(activity - mean) / max(std, 1)
        score += deviation * weights["activity"]

        if ip != baseline.get("last_ip", ""):
            score += weights["ip_change"]
        if tz != baseline.get("last_tz", ""):
            score += weights["timezone"]

    score += (cpu / 100.0) * weights["cpu"]
    return min(score, 1.0)

def classify_risk(score: float) -> str:
    """
    Convert numeric risk score into one of four levels:
    - low       (0.0 - 0.2)
    - medium    (0.2 - 0.5)
    - high      (0.5 - 0.7)
    - critical  (0.7 - 1.0)
    """
    if score < 0.2:
        return "low"
    elif score < 0.5:
        return "medium"
    elif score < 0.7:
        return "high"
    else:
        return "critical"
