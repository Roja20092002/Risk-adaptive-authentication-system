# tests/run_scenarios.py
import requests
import time
import random
import uuid
import psutil
import threading
import csv
from datetime import datetime

SERVER = 'http://127.0.0.1:5000'
SCENARIO_DURATION = 15
HEARTBEAT_DELAY = 5

METRICS = []
METRICS_LOCK = threading.Lock()


def log(msg: str) -> None:
    """Compact timestamped logger."""
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


class ClientAgent(threading.Thread):
    def __init__(self, client_id: str, activity_bias: float, scenario_label: str, ip: str, tz: str, mean: float):
        super().__init__()
        self.client_id = client_id
        self.activity_bias = activity_bias
        self.scenario_label = scenario_label
        self.current_ip = ip
        self.current_tz = tz
        self.baseline_mean = mean

        self.session_id = None
        self.access_token = None
        self.refresh_token = None

        self.is_running = True
        self.mfa_count = 0
        self.ip_change = False
        self.cpu_spike = False

    def log_metric(self, data: dict, latency: float = None) -> None:
        with METRICS_LOCK:
            METRICS.append({
                'timestamp': datetime.now().isoformat(),
                'client_id': self.client_id,
                'scenario': self.scenario_label,
                'risk': data.get('risk'),
                'ttl': data.get('ttl'),
                'state': data.get('state'),
                'mfa_count': self.mfa_count,
                'ip_change': self.ip_change,
                'cpu_spike': self.cpu_spike,
                'latency_s': latency,
                'activity_bias': self.activity_bias
            })

    def login(self) -> None:
        payload = {
            'user': 'u',
            'client_id': self.client_id,
            'ip': self.current_ip,
            'tz': self.current_tz,
            'baseline_mean': self.baseline_mean
        }
        resp = requests.post(f'{SERVER}/login', json=payload)
        resp.raise_for_status()
        r = resp.json()
        self.session_id = r['session_id']
        self.access_token = r['access_token']
        self.refresh_token = r['refresh_token']
        log(f"{self.client_id} login ok ({self.session_id[:6]})")

    def measure(self) -> dict:
        act = random.normalvariate(self.baseline_mean, 0.5)
        cpu = 95.0 if self.cpu_spike else psutil.cpu_percent(interval=None)
        ip = '9.9.9.9' if self.ip_change else self.current_ip
        return {'activity': act, 'cpu': cpu, 'ip': ip, 'tz': self.current_tz, 'device_trust': 1.0}

    def run(self) -> None:
        try:
            self.login()
        except Exception as e:
            log(f"{self.client_id} login fail: {e}")
            return

        while self.is_running:
            start = time.time()
            try:
                hb = requests.post(
                    f'{SERVER}/heartbeat',
                    json={'session_id': self.session_id, 'summary': self.measure()}
                )
                hb.raise_for_status()
                j = hb.json()

                if j.get('decision') == 'stepup':
                    self.mfa_count += 1
                    log(f"{self.client_id} STEP-UP risk={j.get('risk')} ttl={j.get('ttl')}")
                    rr = requests.post(f'{SERVER}/refresh', json={'refresh_token': self.refresh_token, 'otp_ok': True})
                    if rr.status_code != 200:
                        log(f"{self.client_id} refresh fail (status={rr.status_code})")
                        break

                elapsed = time.time() - start
                self.log_metric(j, latency=elapsed)

            except Exception as e:
                log(f"{self.client_id} err: {e}")
                break

            elapsed = time.time() - start
            time.sleep(max(0, HEARTBEAT_DELAY - elapsed))

    def stop(self) -> None:
        self.is_running = False


def run_scenario(agents: list, dur: int, label: str, cfg: dict) -> None:
    log(f"Scenario {label} ({dur}s)")
    for a in agents:
        a.scenario_label = label
        a.activity_bias = cfg.get('activity_bias', a.activity_bias)
        a.ip_change = cfg.get('ip_change', False)
        a.cpu_spike = cfg.get('cpu_spike', False)
    time.sleep(dur)
    log(f"{label} done")


def main() -> None:
    NUM_CLIENTS = 10
    IPs = [f'10.0.0.{i}' for i in range(1, 11)]
    TZs = ['UTC', 'EST', 'PST', 'GMT+3']
    MEAN_RANGE = (4.0, 8.0)

    agents = [
        ClientAgent(
            client_id=f'agent-{i+1}',
            activity_bias=random.uniform(*MEAN_RANGE),
            scenario_label='Baseline',
            ip=random.choice(IPs),
            tz=random.choice(TZs),
            mean=random.uniform(*MEAN_RANGE)
        )
        for i in range(NUM_CLIENTS)
    ]

    for a in agents:
        a.start()

    scenarios = [
        ('S1_Normal', SCENARIO_DURATION * 2, {'activity_bias': 5, 'ip_change': False, 'cpu_spike': False}),
        ('S2_Drift', SCENARIO_DURATION, {'activity_bias': 8, 'ip_change': False, 'cpu_spike': False}),
        ('S3_IPChange', SCENARIO_DURATION, {'activity_bias': 5, 'ip_change': True, 'cpu_spike': False}),
        ('S4_CPU', SCENARIO_DURATION, {'activity_bias': 5, 'ip_change': False, 'cpu_spike': True}),
        ('S5_Attack', SCENARIO_DURATION, {'activity_bias': 8, 'ip_change': True, 'cpu_spike': True}),
        ('S6_Recovery', SCENARIO_DURATION * 2, {'activity_bias': 5, 'ip_change': False, 'cpu_spike': False}),
    ]

    for label, dur, cfg in scenarios:
        run_scenario(agents, dur, label, cfg)

    for a in agents:
        a.stop()
    for a in agents:
        a.join()

    if METRICS:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'risk_adaptive_metrics_{timestamp}.csv'
        with open(filename, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=METRICS[0].keys())
            writer.writeheader()
            writer.writerows(METRICS)
        log(f"✅ Saved {len(METRICS)} metrics → {filename}")
    else:
        log("❌ No metrics collected")


if __name__ == '__main__':
    main()
