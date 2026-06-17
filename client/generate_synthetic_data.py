# generate_synthetic_data.py
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))  # <-- MUST be before imports

import json
import random
import csv
from datetime import datetime

from server import config
from server.risk_model import compute_risk

# ---------------- Configuration ----------------
N_SESSIONS = 10000  # adjust to 5000–10000
OUT_FILE = os.path.join(config.DATA_DIR, "synthetic_sessions.csv")
os.makedirs(config.DATA_DIR, exist_ok=True)

# ---------------- Helper ----------------
def gen_session(client_id: str):
    """Generate a synthetic heartbeat summary and risk label."""
    baseline = {
        "mean_activity": random.uniform(4, 8),
        "std_activity": random.uniform(0.5, 1.5),
        "last_ip": random.choice(config.IPs),
        "last_tz": random.choice(config.TZs),
    }

    # Simulate variations
    ip = random.choice(config.IPs)
    tz = random.choice(config.TZs)
    cpu = random.gauss(50, 20)
    activity = random.gauss(baseline["mean_activity"], baseline["std_activity"])
    device_trust = random.uniform(0.8, 1.0)

    summary = {
        "activity": round(activity, 2),
        "cpu": round(cpu, 2),
        "ip": ip,
        "tz": tz,
        "device_trust": round(device_trust, 2),
    }

    risk = compute_risk(summary, baseline, weights=config.WEIGHTS)

    # Optional: label for supervised ML (e.g., 0=low, 1=high)
    label = 1 if risk >= 0.5 else 0

    return {
        "timestamp": datetime.utcnow().isoformat(),
        "client_id": client_id,
        **summary,
        "risk_score": risk,
        "label": label,
    }

# ---------------- Main ----------------
def main():
    print(f"🚀 Generating {N_SESSIONS} synthetic sessions...")
    data = [gen_session(f"client-{i}") for i in range(N_SESSIONS)]

    with open(OUT_FILE, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)

    print(f"✅ Saved {len(data)} rows → {OUT_FILE}")

if __name__ == "__main__":
    main()
