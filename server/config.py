from typing import Dict, List, Tuple

# =====================================================
# 🧱 REDIS CONFIGURATION
# =====================================================
REDIS_HOST = 'localhost'
REDIS_PORT = 6379
REDIS_DB = 0
REDIS_DECODE_RESPONSES = True

# =====================================================
# ⚙️ RISK MODEL PARAMETERS
# =====================================================
# Heuristic weights (used if ML model unavailable)
WEIGHTS: Dict[str, float] = {
    'activity': 0.4,
    'ip_change': 0.2,
    'timezone': 0.2,
    'device': 0.2,
    'cpu': 0.2
}

# TTL mapping based on risk classification
TTL_MAP: List[Tuple[float, int]] = [
    (0.2, 3600),  # low risk → 1 hour
    (0.5, 900),   # medium risk → 15 min
    (0.7, 300),   # high risk → 5 min
    (1.0, 30)     # critical risk → 30 sec
]

# Hysteresis counters to avoid oscillation
HYSTERESIS_HIGH: int = 1
HYSTERESIS_LOW: int = 3

# =====================================================
# 📊 BASELINE & CPU THRESHOLDS
# =====================================================
BASELINE_MEAN_ACTIVITY: float = 5.0
BASELINE_STD_ACTIVITY: float = 1.0
CPU_ANOMALY_THRESHOLD: float = 80.0

# =====================================================
# ⏱️ SESSION & TOKEN DEFAULTS
# =====================================================
DEFAULT_TTL: int = 3600  # seconds
ACCESS_TOKEN_EXPIRY: int = DEFAULT_TTL
REFRESH_TOKEN_EXPIRY: int = 86400  # 24 hours

# =====================================================
# 🪵 LOGGING & FILE PATHS
# =====================================================
DATA_DIR: str = "data"
HEARTBEAT_LOG_FILE: str = f"{DATA_DIR}/heartbeats_log.csv"

# =====================================================
# 🧠 ML MODEL PATH
# =====================================================
MODEL_PATH: str = "models/risk_model.pkl"  # trained model file

# =====================================================
# 🧠 DYNAMIC ML RETRAINING SETTINGS
# =====================================================
RETRAIN_EVERY: int = 500  # retrain after every N heartbeat records
ENABLE_DYNAMIC_ML: bool = True  # set False to disable dynamic retraining

# =====================================================
# 🧪 CLIENT SIMULATION PARAMETERS
# =====================================================
NUM_CLIENTS: int = 10
SCENARIO_DURATION: int = 15   # seconds per test scenario
HEARTBEAT_DELAY: int = 5      # seconds between heartbeats

IPs: List[str] = [f'10.0.0.{i}' for i in range(1, 11)]
TZs: List[str] = ['UTC', 'EST', 'PST', 'GMT+3']

# Typical activity mean range for generating behavior samples
MEAN_RANGE: Tuple[float, float] = (4.0, 8.0)
