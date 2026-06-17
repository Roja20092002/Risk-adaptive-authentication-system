# server/dashboard.py
from flask import Flask, jsonify, render_template
import pandas as pd
import os
import json
from collections import Counter
from datetime import datetime

app = Flask(__name__, template_folder="../templates")

DATA_PATH = os.path.join("server", "data", "metrics", "scalability_results.xlsx")
HEARTBEAT_LOG = os.path.join("data", "heartbeats_log.jsonl")

@app.route("/")
def home():
    return render_template("dashboard.html")

@app.route("/api/risk")
def get_risk_data():
    """Aggregates recent heartbeat logs into risk summaries + trends."""
    if not os.path.exists(HEARTBEAT_LOG):
        return jsonify({
            "risk_distribution": {},
            "active_sessions": {},
            "scenario_summary": [],
            "risk_trend": []
        })

    try:
        # Read heartbeat logs
        records = []
        with open(HEARTBEAT_LOG, "r") as f:
            for line in f:
                try:
                    records.append(json.loads(line.strip()))
                except json.JSONDecodeError:
                    pass

        if not records:
            return jsonify({
                "risk_distribution": {},
                "active_sessions": {},
                "scenario_summary": [],
                "risk_trend": []
            })

        df = pd.DataFrame(records)

        # ---- Risk Distribution ----
        risk_counts = dict(Counter(df["risk_class"]))

        # ---- Active Sessions ----
        active_counts = dict(Counter(df["state"]))

        # ---- Scenario Avg Risk ----
        scenario_summary = (
            df.groupby("client_id")["risk"].mean().reset_index()
        )
        scenario_summary.rename(columns={"client_id": "scenario", "risk": "avg_risk"}, inplace=True)
        scenario_summary = scenario_summary.to_dict(orient="records")

        # ---- Risk Trend (time series) ----
        # Convert timestamps → datetime
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        # Aggregate by minute (or 10-sec intervals if you prefer)
        trend_df = (
            df.groupby(pd.Grouper(key="timestamp", freq="10s"))["risk"]
            .mean()
            .dropna()
            .reset_index()
        )
        trend_df["timestamp"] = trend_df["timestamp"].dt.strftime("%H:%M:%S")
        risk_trend = trend_df.to_dict(orient="records")

        return jsonify({
            "risk_distribution": risk_counts,
            "active_sessions": active_counts,
            "scenario_summary": scenario_summary,
            "risk_trend": risk_trend
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/scalability")
def get_scalability_data():
    
    if os.path.exists(DATA_PATH):
        try:
            df = pd.read_excel(DATA_PATH)
            return jsonify(df.to_dict(orient="records"))
        except Exception as e:
            return jsonify({"error": str(e)}), 500
    else:
        return jsonify([])

@app.route("/api/scalability_summary")
def get_scalability_summary():
    """Returns the summary of scalability results as JSON."""
    summary_path = os.path.join("server", "data", "metrics", "scalability_summary.json")
    if os.path.exists(summary_path):
        with open(summary_path, "r") as f:
            return jsonify(json.load(f))
    else:
        return jsonify([])


if __name__ == "__main__":
    print("📊 Dashboard running on http://127.0.0.1:5050")
    app.run(debug=True, port=5050)
