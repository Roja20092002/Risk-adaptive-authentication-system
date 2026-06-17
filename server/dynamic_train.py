"""
server/dynamic_train.py
-----------------------
Autonomous Incremental Retraining Daemon for RiskAdaptive

✅ Monitors heartbeats log in real time
✅ Auto-retrains when N new records detected
✅ Flattens nested JSON safely
✅ Thread-safe, non-blocking
"""

import os
import json
import time
import threading
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from datetime import datetime
from server import config


# ================================================
# ⚙️ Configuration
# ================================================
HEARTBEAT_FILE = os.path.join("data", "heartbeats_log.jsonl")
CACHE_FILE = os.path.join("server", "data", "incremental_cache.csv")
MODEL_PATH = os.path.join("models", "risk_model.pkl")
OFFSET_TRACKER = os.path.join("server", "data", "last_offset.txt")

RETRAIN_THRESHOLD = 500      # Number of new heartbeats required to retrain
CHECK_INTERVAL = 30          # Check every 30 seconds
LOCK = threading.Lock()      # Prevent concurrent retraining


# ================================================
# 🧠 Load only new heartbeat records
# ================================================
def load_new_records():
    if not os.path.exists(HEARTBEAT_FILE):
        print("⚠️ No heartbeat log found.")
        return pd.DataFrame()

    last_offset = 0
    if os.path.exists(OFFSET_TRACKER):
        with open(OFFSET_TRACKER, "r") as f:
            try:
                last_offset = int(f.read().strip() or 0)
            except ValueError:
                last_offset = 0

    new_records, bytes_read = [], 0
    with open(HEARTBEAT_FILE, "r") as f:
        f.seek(last_offset)
        for line in f:
            bytes_read += len(line)
            try:
                rec = json.loads(line.strip())
                new_records.append(rec)
            except json.JSONDecodeError:
                continue

    with open(OFFSET_TRACKER, "w") as f:
        f.write(str(last_offset + bytes_read))

    if not new_records:
        return pd.DataFrame()

    df = pd.DataFrame(new_records)
    print(f"📥 Loaded {len(df)} new heartbeat records.")
    return df


# ================================================
# 🧹 Merge cache + flatten summary
# ================================================
def update_cache(new_df):
    os.makedirs(os.path.dirname(CACHE_FILE), exist_ok=True)
    if os.path.exists(CACHE_FILE):
        old_df = pd.read_csv(CACHE_FILE)
        df = pd.concat([old_df, new_df], ignore_index=True)
    else:
        df = new_df

    df.to_csv(CACHE_FILE, index=False)
    print(f"💾 Cache updated → {len(df)} total records.")
    return df


# ================================================
# 🧠 Train Model
# ================================================
def train_model(df):
    if df.empty:
        print("⚠️ No data available for training.")
        return False

    # Flatten nested summary
    if "summary" in df.columns:
        print("🧩 Flattening 'summary' column...")
        summary_df = pd.json_normalize(df["summary"])
        summary_df.columns = [f"summary.{c}" for c in summary_df.columns]
        df = pd.concat([df.drop(columns=["summary"]), summary_df], axis=1)

    # Select feature columns dynamically
    numeric_cols = [c for c in df.columns if any(k in c for k in ["activity", "cpu"])]
    if len(numeric_cols) < 2 or "risk" not in df.columns:
        print(f"❌ Missing expected features. Found: {list(df.columns)}")
        return False

    df = df.dropna(subset=numeric_cols + ["risk"])
    X = df[numeric_cols].fillna(0)
    y = df["risk"].fillna(0)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(n_estimators=50, random_state=42)
    model.fit(X_train, y_train)
    score = model.score(X_test, y_test)

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump({"model": model, "scaler": scaler}, MODEL_PATH)
    print(f"✅ Model retrained successfully → {MODEL_PATH}")
    print(f"📊 Validation R² Score: {score:.3f}")
    return True


# ================================================
# 🔄 Incremental Retraining Logic
# ================================================
def retrain_incremental():
    with LOCK:
        try:
            new_df = load_new_records()
            new_count = len(new_df)
            if new_count == 0:
                return False

            full_df = update_cache(new_df)
            if new_count >= RETRAIN_THRESHOLD:
                print(f"🚀 Threshold reached ({new_count}/{RETRAIN_THRESHOLD}). Retraining...")
                return train_model(full_df)
            else:
                remaining = RETRAIN_THRESHOLD - new_count
                print(f"⌛ Only {new_count} new records. Waiting for {remaining} more to retrain the model.")
                return False
        except Exception as e:
            print(f"❌ Retrain failed: {e}")
            return False


# ================================================
# 🧵 Background Watcher
# ================================================
def watch_for_new_data():
    print(f"👀 Auto-retraining watcher started (interval={CHECK_INTERVAL}s, threshold={RETRAIN_THRESHOLD}).")
    while True:
        retrain_incremental()
        time.sleep(CHECK_INTERVAL)


# ================================================
# 🚀 Start Watcher Thread
# ================================================
def start_background_watcher():
    thread = threading.Thread(target=watch_for_new_data, daemon=True)
    thread.start()
    print("🧠 Background retraining thread is running.")


if __name__ == "__main__":
    print("🔄 Starting autonomous incremental retraining daemon...")
    start_background_watcher()

    # Keep alive (Ctrl+C to stop)
    try:
        while True:
            time.sleep(60)
    except KeyboardInterrupt:
        print("\n🛑 Retraining daemon stopped.")
