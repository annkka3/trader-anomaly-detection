from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
SQL_DIR = ROOT_DIR / "sql"
OUTPUT_DIR = ROOT_DIR / "outputs"
NOTEBOOK_DIR = ROOT_DIR / "notebooks"
DB_PATH = DATA_DIR / "trader_anomaly_detection.duckdb"

RANDOM_SEED = 31415
ACCOUNT_COUNT = 9_200
REGISTRATION_START = "2025-01-01"
REGISTRATION_END = "2025-12-31"

CHANNEL_WEIGHTS = {
    "organic": 0.23,
    "paid_social": 0.18,
    "affiliates": 0.17,
    "influencers": 0.10,
    "direct": 0.14,
    "community": 0.18,
}

COUNTRY_CONFIG = {
    "United States": {"weight": 0.16, "timezone": "America/New_York", "cities": ["New York", "Chicago", "Miami", "Dallas"]},
    "United Kingdom": {"weight": 0.09, "timezone": "Europe/London", "cities": ["London", "Manchester", "Birmingham"]},
    "Germany": {"weight": 0.07, "timezone": "Europe/Berlin", "cities": ["Berlin", "Frankfurt", "Hamburg"]},
    "Poland": {"weight": 0.06, "timezone": "Europe/Warsaw", "cities": ["Warsaw", "Krakow", "Wroclaw"]},
    "Spain": {"weight": 0.05, "timezone": "Europe/Madrid", "cities": ["Madrid", "Barcelona", "Valencia"]},
    "Canada": {"weight": 0.05, "timezone": "America/Toronto", "cities": ["Toronto", "Vancouver", "Montreal"]},
    "Brazil": {"weight": 0.08, "timezone": "America/Sao_Paulo", "cities": ["Sao Paulo", "Rio de Janeiro", "Curitiba"]},
    "Mexico": {"weight": 0.05, "timezone": "America/Mexico_City", "cities": ["Mexico City", "Guadalajara", "Monterrey"]},
    "United Arab Emirates": {"weight": 0.04, "timezone": "Asia/Dubai", "cities": ["Dubai", "Abu Dhabi", "Sharjah"]},
    "India": {"weight": 0.10, "timezone": "Asia/Kolkata", "cities": ["Mumbai", "Delhi", "Bengaluru"]},
    "Philippines": {"weight": 0.03, "timezone": "Asia/Manila", "cities": ["Manila", "Cebu", "Davao"]},
    "Nigeria": {"weight": 0.05, "timezone": "Africa/Lagos", "cities": ["Lagos", "Abuja", "Port Harcourt"]},
    "South Africa": {"weight": 0.03, "timezone": "Africa/Johannesburg", "cities": ["Johannesburg", "Cape Town", "Durban"]},
    "Turkey": {"weight": 0.04, "timezone": "Europe/Istanbul", "cities": ["Istanbul", "Ankara", "Izmir"]},
}

KYC_WEIGHTS = {
    "verified": 0.89,
    "pending": 0.04,
    "rejected": 0.07,
}

CHALLENGE_TYPE_WEIGHTS = {
    "standard": 0.46,
    "aggressive": 0.21,
    "swing": 0.20,
    "evaluation_trial": 0.13,
}

CHALLENGE_PRODUCTS = {
    "standard": [25_000, 50_000, 100_000],
    "aggressive": [25_000, 50_000, 100_000],
    "swing": [50_000, 100_000, 150_000],
    "evaluation_trial": [10_000, 25_000],
}

SYMBOL_UNIVERSE = [
    "EURUSD",
    "GBPUSD",
    "USDJPY",
    "XAUUSD",
    "NAS100",
    "US30",
    "GER40",
    "BTCUSD",
    "ETHUSD",
    "XTIUSD",
]

VIOLATION_TYPES = [
    "daily_loss_breach",
    "max_drawdown_breach",
    "weekend_holding",
    "consistency_breach",
    "copy_trading_alert",
    "vpn_usage_alert",
]
