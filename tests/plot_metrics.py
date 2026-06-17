# tests/plot_metrics.py
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# --- CONFIGURATION ---
CSV_FILE = 'risk_adaptive_metrics.csv'
FIXED_MFA_INTERVAL_MINUTES = 30 
# Total duration of test run is automatically calculated from the CSV data

def load_data():
    """Loads and preprocesses the metrics data."""
    try:
        df = pd.read_csv(CSV_FILE)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        # Calculate time elapsed since the first recorded event
        df['time_elapsed'] = (df['timestamp'] - df['timestamp'].min()).dt.total_seconds()
        return df
    except FileNotFoundError:
        print(f"Error: CSV file '{CSV_FILE}' not found. Did you run run_scenarios.py first?")
        return None

def plot_risk_and_ttl(df):
    """Plot 1: Average TTL per session vs risk over time."""
    
    # Calculate key metrics grouped by time for plotting stability
    plot_df = df.groupby(['time_elapsed', 'scenario']).agg(
        avg_risk=('current_risk', 'mean'),
        avg_ttl=('current_ttl', 'mean')
    ).reset_index()

    fig, ax1 = plt.subplots(figsize=(12, 6))
    
    # Risk Score (Primary Y-axis, left)
    color = 'tab:red'
    ax1.set_xlabel('Time Elapsed (seconds)')
    ax1.set_ylabel('Average Risk Score', color=color)
    ax1.plot(plot_df['time_elapsed'], plot_df['avg_risk'], color=color, label='Avg Risk Score')
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.axhline(y=0.5, color='r', linestyle='--', linewidth=0.8, label='Step-up Threshold (0.5)')
    
    # TTL (Secondary Y-axis, right)
    ax2 = ax1.twinx()
    color = 'tab:blue'
    ax2.set_ylabel('Average Token TTL (seconds)', color=color)
    ax2.plot(plot_df['time_elapsed'], plot_df['avg_ttl'], color=color, linestyle='-', label='Avg Adaptive TTL')
    ax2.tick_params(axis='y', labelcolor=color)
    
    # Add scenario labels
    # Calculate scenario boundaries for clearer visualization
    scenario_times = df.groupby('scenario')['time_elapsed'].agg(['min', 'max']).reset_index()
    for index, row in scenario_times.iterrows():
        mid_time = (row['min'] + row['max']) / 2
        ax1.axvline(x=row['min'], color='grey', linestyle=':', linewidth=0.5)
        ax1.annotate(row['scenario'].replace('S', 'S\n'), (mid_time, 0), ha='center', va='top', rotation=0, 
                     xycoords=('data', 'axes fraction'), fontsize=8.5)
    
    fig.tight_layout()
    plt.title('Plot 1: Risk-Adaptive Session TTL and Risk Over Time')
    plt.savefig('plot_risk_ttl.png')
    print("✅ Plot 1: plot_risk_ttl.png saved.")
    plt.close()

def plot_mfa_comparison(df):
    """Plot 2: MFA prompts comparison (Risk-Adaptive vs Fixed-Interval)."""
    
    total_time_s = df['time_elapsed'].max()
    num_clients = df['client_id'].nunique()
    
    # 1. Risk-Adaptive MFA (Total step-ups across all clients)
    # Get the maximum MFA count reached by any agent, and multiply by number of clients
    # Note: In the run_scenarios script, mfa_count is incremented once per detection event per agent.
    total_mfa_adaptive = df.groupby('client_id')['mfa_count'].max().sum()
    
    # 2. Fixed-Interval MFA (Simulated)
    # Fixed MFA interval in seconds
    fixed_interval_s = FIXED_MFA_INTERVAL_MINUTES * 60
    # Number of fixed MFA prompts per session over the total test duration
    fixed_mfa_per_session = np.ceil(total_time_s / fixed_interval_s)
    total_mfa_fixed = fixed_mfa_per_session * num_clients
    
    mfa_data = {
        'System': ['Risk-Adaptive', f'Fixed Interval\n({FIXED_MFA_INTERVAL_MINUTES} min)'],
        'Total MFA Prompts': [total_mfa_adaptive, total_mfa_fixed]
    }
    
    plt.figure(figsize=(8, 6))
    bars = plt.bar(mfa_data['System'], mfa_data['Total MFA Prompts'], color=['#3CB371', '#FF8C00'])
    plt.ylabel('Total MFA Prompts During Test')
    plt.title(f'Plot 2: MFA Frequency Comparison ({int(total_time_s)}s Total Test Duration)')
    
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 0.5, str(int(yval)), ha='center', va='bottom')

    plt.savefig('plot_mfa_comparison.png')
    print("✅ Plot 2: plot_mfa_comparison.png saved.")
    plt.close()

def plot_detection_latency(df):
    """Plot 3: Detection latency CDF for anomalies."""
    
    latency_data = df[df['detection_latency_s'].notna()]['detection_latency_s'].sort_values()
    
    if latency_data.empty:
        print("Skipping Plot 3: No detection latency data (no step-ups occurred or detected).")
        return
        
    n = len(latency_data)
    y = np.arange(1, n + 1) / n # CDF
    
    plt.figure(figsize=(8, 6))
    plt.plot(latency_data, y, marker='o', linestyle='-', markersize=4, alpha=0.7)
    plt.xlabel('Detection Latency (seconds)')
    plt.ylabel('CDF (Cumulative Distribution Function)')
    plt.title('Plot 3: Detection Latency CDF for Anomalies (Time to Step-Up)')
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.savefig('plot_latency_cdf.png')
    print("✅ Plot 3: plot_latency_cdf.png saved.")
    plt.close()

def main():
    df = load_data()
    if df is None:
        return

    plot_risk_and_ttl(df)
    plot_mfa_comparison(df)
    plot_detection_latency(df)
    
    # Optional: Print summary table
    mfa_summary = df.groupby('client_id')['mfa_count'].max().reset_index()
    print("\n--- MFA Prompt Summary per Client ---")
    print(mfa_summary)

if __name__ == '__main__':
    main()