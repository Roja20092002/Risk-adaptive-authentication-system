# analyze_metrics.py
import pandas as pd
import matplotlib.pyplot as plt
import json
from datetime import datetime
import glob

# ---------------- Load Metrics ----------------
def load_metrics(csv_file=None, jsonl_file=None):
    if csv_file:
        df = pd.read_csv(csv_file, parse_dates=['timestamp'])
    elif jsonl_file:
        records = []
        with open(jsonl_file, 'r') as f:
            for line in f:
                records.append(json.loads(line))
        df = pd.DataFrame(records)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
    else:
        # Load latest CSV automatically
        files = glob.glob("risk_adaptive_metrics_*.csv")
        files.sort()
        if not files:
            raise FileNotFoundError("No metrics file found")
        df = pd.read_csv(files[-1], parse_dates=['timestamp'])
    return df

# ---------------- Scenario Risk Analysis ----------------
def plot_risk_over_time(df):
    scenarios = df['scenario'].unique()
    plt.figure(figsize=(12,6))
    for scenario in scenarios:
        subset = df[df['scenario']==scenario]
        avg_risk = subset.groupby('timestamp')['risk'].mean()
        plt.plot(avg_risk.index, avg_risk.values, label=scenario)
    plt.xticks(rotation=45)
    plt.xlabel("Time")
    plt.ylabel("Average Risk")
    plt.title("Average Risk Over Time per Scenario")
    plt.legend()
    plt.tight_layout()
    plt.show()

def stepup_analysis(df):
    stepups = df[df['state']=='stepup_required']
    counts = stepups.groupby('scenario').size()
    counts.plot(kind='bar', color='orange', figsize=(8,5))
    plt.xlabel("Scenario")
    plt.ylabel("Step-up Events")
    plt.title("Step-up Events per Scenario")
    plt.show()

def ttl_analysis(df):
    df.groupby('scenario')['ttl'].mean().plot(kind='bar', color='green', figsize=(8,5))
    plt.xlabel("Scenario")
    plt.ylabel("Average TTL (seconds)")
    plt.title("Average Session TTL per Scenario")
    plt.show()

# ---------------- Main ----------------
if __name__ == "__main__":
    df = load_metrics()  # automatically loads latest CSV
    print(f"Loaded {len(df)} metrics entries")

    plot_risk_over_time(df)
    stepup_analysis(df)
    ttl_analysis(df)

    # Optional: save summary stats
    summary = df.groupby('scenario').agg(
        avg_risk=('risk','mean'),
        max_risk=('risk','max'),
        stepup_count=('state', lambda x: (x=='stepup_required').sum()),
        avg_ttl=('ttl','mean')
    ).reset_index()
    print(summary)
    summary.to_csv("metrics_summary.csv", index=False)
    print("✅ Summary saved → metrics_summary.csv")
