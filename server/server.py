# type: ignore
# server.py

import os
import sys
import json
import uuid
from datetime import datetime, timezone
from flask import Flask, request, jsonify
import redis
import joblib
import numpy as np
import logging
from threading import Thread
import pandas as pd
import warnings

warnings.filterwarnings("ignore", message="X does not have valid feature names")

# ---------------- Local Imports / Config ----------------
from server.config import (
    REDIS_HOST,
    REDIS_PORT,
    REDIS_DB,
    REDIS_DECODE_RESPONSES,
    DATA_DIR,
    MODEL_PATH,
    DEFAULT_TTL,
    REFRESH_TOKEN_EXPIRY,
    BASELINE_MEAN_ACTIVITY,
    BASELINE_STD_ACTIVITY,
    HYSTERESIS_LOW,
    WEIGHTS,
)

# Background retraining starter (dynamic_train.start_background_watcher must exist)
from server.dynamic_train import start_background_watcher

# ---------------- Logging Setup ----------------
logging.getLogger("waitress").setLevel(logging.ERROR)
logging.getLogger("waitress.queue").setLevel(logging.ERROR)

# ---------------- Path fix ----------------
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# ---------------- Flask & Redis ----------------
app = Flask(__name__)

print(f"🔌 Connecting to Redis at {REDIS_HOST}:{REDIS_PORT}...")
try:
    r = redis.Redis(
        host=REDIS_HOST,
        port=REDIS_PORT,
        db=REDIS_DB,
        decode_responses=REDIS_DECODE_RESPONSES,
        socket_connect_timeout=3,
    )
    r.ping()
    print("✅ Redis connection successful.")
except redis.exceptions.ConnectionError:
    print("❌ Redis connection failed! Please start Redis first (e.g. `redis-server`).")
    sys.exit(1)

# ---------------- Load ML Model ----------------
model = None
if os.path.exists(MODEL_PATH):
    try:
        model = joblib.load(MODEL_PATH)
        print(f"✅ ML model loaded from {MODEL_PATH}")
    except Exception as e:
        print(f"⚠️ ML model load failed: {e}")
else:
    print(f"⚠️ No model found at {MODEL_PATH}, using heuristic risk calculation.")

# ---------------- Start background retraining daemon ----------------
try:
    start_background_watcher()
    print("🧠 Background retraining watcher started.")
except Exception as e:
    print(f"⚠️ Could not start background watcher: {e}")

# ---------------- Helper functions ----------------
def gen_token() -> str:
    return uuid.uuid4().hex


def utc_now_ts() -> int:
    return int(datetime.now(timezone.utc).timestamp())


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def log_heartbeat(client_id: str, summary: dict, risk: float, risk_class: str, state: str):
    """
    Write heartbeat to:
      - cumulative file (heartbeats_log_all.jsonl) for retraining
      - latest-run file (heartbeats_log_latest.jsonl) for dashboard display
    """
    os.makedirs(DATA_DIR, exist_ok=True)
    log_entry = {
        "timestamp": utc_now_iso(),
        "client_id": client_id,
        "summary": summary,
        "risk": risk,
        "risk_class": risk_class,
        "state": state,
    }

    all_log = os.path.join(DATA_DIR, "heartbeats_log_all.jsonl")
    latest_log = os.path.join(DATA_DIR, "heartbeats_log_latest.jsonl")

    # Append to cumulative (training) log
    try:
        with open(all_log, "a") as f_all:
            f_all.write(json.dumps(log_entry) + "\n")
    except Exception as e:
        print(f"⚠️ Failed to append to cumulative log: {e}")

    # Append to latest-run log (this run was reset at server startup)
    try:
        with open(latest_log, "a") as f_latest:
            f_latest.write(json.dumps(log_entry) + "\n")
    except Exception as e:
        print(f"⚠️ Failed to append to latest log: {e}")


def compute_risk(summary, baseline, model=None, weights=None):
    """
    Compute the risk score:
      - If an ML model is available and compatible, use it.
      - Otherwise fall back to weighted heuristic.
    The model may be a raw sklearn estimator or a dict { "model": estimator, "scaler": scaler }.
    """
    weights = weights or WEIGHTS

    # Try ML model prediction if available
    if model:
        try:
            # support model packaged with scaler: {"model": model_obj, "scaler": scaler_obj}
            if isinstance(model, dict) and "model" in model:
                model_obj = model["model"]
                scaler = model.get("scaler")
                # order: activity, cpu (matches training features)
                features = [float(summary.get("activity", 0)), float(summary.get("cpu", 0))]
                X = np.array(features).reshape(1, -1)
                if scaler:
                    X = scaler.transform(X)
                risk_score = float(model_obj.predict(X)[0])
                return float(np.clip(risk_score, 0.0, 1.0))
            else:
                # if model is a plain estimator that expects named features
                try:
                    # Build DataFrame if possible
                    feats = {}
                    if hasattr(model, "feature_names_in_"):
                        for feat in model.feature_names_in_:
                            feats[feat] = float(summary.get(feat, 0))
                        X_df = pd.DataFrame([feats])
                        risk_score = float(model.predict(X_df)[0])
                        return float(np.clip(risk_score, 0.0, 1.0))
                except Exception:
                    # final fallback to simple numeric vector
                    features = [float(summary.get("activity", 0)), float(summary.get("cpu", 0))]
                    X = np.array(features).reshape(1, -1)
                    risk_score = float(model.predict(X)[0])
                    return float(np.clip(risk_score, 0.0, 1.0))
        except Exception as e:
            print(f"⚠️ ML model prediction failed, falling back to heuristic: {e}")

    # Fallback heuristic
    try:
        score = 0.0
        activity = float(summary.get("activity", 0))
        cpu = float(summary.get("cpu", 0))
        ip = summary.get("ip", "")
        tz = summary.get("tz", "")

        if baseline:
            deviation = abs(activity - baseline.get("mean_activity", 0)) / max(baseline.get("std_activity", 1), 1)
            score += deviation * weights.get("activity", 0)
            if ip != baseline.get("last_ip", ""):
                score += weights.get("ip_change", 0)
            if tz != baseline.get("last_tz", ""):
                score += weights.get("timezone", 0)

        score += (cpu / 100.0) * weights.get("cpu", 0)
        return float(min(score, 1.0))
    except Exception as e:
        print(f"⚠️ Heuristic risk computation failed: {e}")
        return 0.0


def classify_risk(score: float) -> str:
    if score < 0.2:
        return "low"
    elif score < 0.5:
        return "medium"
    elif score < 0.7:
        return "high"
    return "critical"


# ---------------- Flask routes ----------------
@app.route("/login", methods=["POST"])
def login():
    try:
        data = request.json or {}
        user = data.get("user", "demo_user")
        client_id = data.get("client_id", "client-1")
        session_id = uuid.uuid4().hex

        baseline = {
            "mean_activity": BASELINE_MEAN_ACTIVITY,
            "std_activity": BASELINE_STD_ACTIVITY,
            "last_ip": data.get("ip", ""),
            "last_tz": data.get("tz", ""),
        }
        # store baseline per client in redis
        r.set(f"baseline:{client_id}", json.dumps(baseline))

        access_token = gen_token()
        refresh_token = gen_token()

        session = {
            "client_id": client_id,
            "user": user,
            "access_token": access_token,
            "refresh_token": refresh_token,
            "risk_score": 0.0,
            "ttl": DEFAULT_TTL,
            "last_seen_ts": utc_now_ts(),
            "state": "active",
            "high_risk_count": 0,
            "low_risk_count": 0,
        }

        r.hset(f"session:{session_id}", mapping={k: str(v) for k, v in session.items()})
        r.setex(f"token:access:{access_token}", DEFAULT_TTL, session_id)
        r.setex(f"token:refresh:{refresh_token}", REFRESH_TOKEN_EXPIRY, session_id)

        return jsonify({"session_id": session_id, "access_token": access_token, "refresh_token": refresh_token, "ttl": DEFAULT_TTL})
    except Exception as e:
        print(f"❌ Login error: {e}")
        return jsonify({"error": "login_failed", "details": str(e)}), 500


@app.route("/heartbeat", methods=["POST"])
def heartbeat():
    try:
        data = request.json or {}
        session_id = data.get("session_id")
        summary = data.get("summary", {})

        if not session_id or not r.exists(f"session:{session_id}"):
            return jsonify({"error": "session_not_found"}), 401

        session = r.hgetall(f"session:{session_id}")
        client_id = session.get("client_id")
        baseline_key = f"baseline:{client_id}"
        baseline = json.loads(r.get(baseline_key) or json.dumps({
            "mean_activity": BASELINE_MEAN_ACTIVITY,
            "std_activity": BASELINE_STD_ACTIVITY,
            "last_ip": "",
            "last_tz": ""
        }))

        # compute risk
        risk = compute_risk(summary, baseline, model=model)
        risk_class = classify_risk(risk)

        # session state and ttl logic
        high_count = int(session.get("high_risk_count", 0))
        low_count = int(session.get("low_risk_count", 0))
        state = session.get("state", "active")
        ttl = int(session.get("ttl", DEFAULT_TTL))

        if risk_class == "critical":
            state = "stepup_required"
            ttl = 20
        elif risk_class == "high":
            ttl = 60
            state = "active"
        elif risk_class == "medium":
            ttl = DEFAULT_TTL
            state = "active"
        elif risk_class == "low":
            ttl = min(DEFAULT_TTL * 2, 600)
            state = "active"

        if risk_class in ["high", "critical"]:
            high_count += 1
            low_count = 0
        elif risk_class == "low":
            low_count += 1
            high_count = 0

        # hysteresis: allow recovery from stepup if enough low readings
        if state == "stepup_required" and low_count >= HYSTERESIS_LOW:
            state = "active"
            ttl = DEFAULT_TTL
            high_count = 0
            low_count = 0

        update = {
            "risk_score": risk,
            "ttl": ttl,
            "last_seen_ts": utc_now_ts(),
            "state": state,
            "high_risk_count": high_count,
            "low_risk_count": low_count,
        }
        r.hset(f"session:{session_id}", mapping={k: str(v) for k, v in update.items()})

        access_token = session.get("access_token")
        if access_token and ttl > 0:
            r.expire(f"token:access:{access_token}", ttl)

        # log heartbeat to files
        log_heartbeat(client_id, summary, risk, risk_class, state)

        resp = {"decision": "allow", "risk": risk, "risk_class": risk_class, "ttl": ttl, "state": state}
        if state == "stepup_required":
            resp["decision"] = "stepup"
        return jsonify(resp)
    except Exception as e:
        print(f"❌ Heartbeat error: {e}")
        return jsonify({"error": "heartbeat_failed", "details": str(e)}), 500


@app.route("/refresh", methods=["POST"])
def refresh():
    try:
        data = request.json or {}
        refresh_token = data.get("refresh_token")
        otp_ok = data.get("otp_ok", False)
        key = f"token:refresh:{refresh_token}"

        if not r.exists(key):
            return jsonify({"error": "invalid_refresh"}), 401

        session_id = r.get(key)
        session = r.hgetall(f"session:{session_id}")

        if session.get("state") == "stepup_required" and not otp_ok:
            return jsonify({"error": "stepup_needed"}), 403

        if session.get("state") == "stepup_required" and otp_ok:
            r.hset(f"session:{session_id}", "state", "active")

        new_access = gen_token()
        ttl = int(session.get("ttl", DEFAULT_TTL))

        old_access = session.get("access_token")
        if old_access:
            r.delete(f"token:access:{old_access}")

        r.setex(f"token:access:{new_access}", ttl, session_id)
        r.hset(f"session:{session_id}", "access_token", new_access)

        return jsonify({"access_token": new_access, "ttl": ttl})
    except Exception as e:
        print(f"❌ Refresh error: {e}")
        return jsonify({"error": "refresh_failed", "details": str(e)}), 500


@app.route("/resource", methods=["GET"])
def resource():
    auth = request.headers.get("Authorization", "").replace("Bearer ", "").strip()
    if not auth or not r.exists(f"token:access:{auth}"):
        return jsonify({"error": "unauthorized"}), 401
    session_id = r.get(f"token:access:{auth}")
    return jsonify({"ok": True, "session": session_id})

# simple health check used by tests and orchestration
@app.route("/health", methods=["GET"])
def health():
    # optionally check Redis / model readiness if you want
    ready = True
    details = {}

    # quick Redis check (non-blocking)
    try:
        r.ping()
        details['redis'] = 'ok'
    except Exception as e:
        ready = False
        details['redis'] = f'error: {e}'

    # model presence check
    if os.path.exists(MODEL_PATH):
        details['model'] = 'loaded'
    else:
        details['model'] = 'missing'

    status_code = 200 if ready else 503
    return jsonify({"status": "ok" if ready else "not_ready", "details": details}), status_code

# ---------------- Main ----------------
if __name__ == "__main__":
    os.makedirs(DATA_DIR, exist_ok=True)

    # Reset the latest-run log at server startup so dashboard shows only the new run
    latest_log = os.path.join(DATA_DIR, "heartbeats_log_latest.jsonl")
    try:
        open(latest_log, "w").close()
        print(f"ℹ️ Cleared latest heartbeat log: {latest_log}")
    except Exception as e:
        print(f"⚠️ Could not clear latest log: {e}")

    print("🚀 Risk-Adaptive Auth Server Starting...")
    print(f"Redis: {REDIS_HOST}:{REDIS_PORT}")
    print(f"Data dir: {DATA_DIR}")
    print(f"Model path: {MODEL_PATH}")
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
