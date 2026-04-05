"""
Global settings, API keys, thresholds, and hyperparameters.
"""

# ── API Keys ──────────────────────────────────────────────────────────────────
ODDS_API_KEY = "YOUR_FREE_KEY_HERE"   # sign up at the-odds-api.com

# ── Data years ────────────────────────────────────────────────────────────────
TRAIN_YEARS = [2020, 2021, 2022, 2023, 2024]
CURRENT_YEAR = 2025

# ── Model features ────────────────────────────────────────────────────────────
FEATURES = [
    "roll_targets",
    "roll_receptions",
    "roll_receiving_yards",
    "roll_target_share",
    "roll_air_yards_share",
    "roll_wopr",
    "roll_racr",
    "roll_ypr",
    "roll_opp_yds_allowed",
    # Uncomment once implied totals are merged:
    # "team_implied_total",
]

ROLLING_WINDOW = 4   # number of prior games for rolling features

# ── Model hyperparameters ─────────────────────────────────────────────────────
XGB_PARAMS = dict(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
)

# ── Monte Carlo ───────────────────────────────────────────────────────────────
N_SIMS = 10_000
DEFAULT_SIGMA_YDS = 32.0
DEFAULT_SIGMA_REC = 2.3
DEFAULT_ODDS = -110

# ── Bet-filter thresholds ─────────────────────────────────────────────────────
EDGE_THRESHOLD_YDS = 8.0   # yards
EDGE_THRESHOLD_REC = 0.6   # receptions
P_OVER_MIN = 0.55
EV_MIN = 0.0

# ── Kalman filter defaults (calibrate from historical data) ───────────────────
KALMAN_Q_TARGET_SHARE = 0.004
KALMAN_R_TARGET_SHARE = 0.007
KALMAN_Q_YARDS = 22.0
KALMAN_R_YARDS = 500.0

# ── Injury play-probability mapping ───────────────────────────────────────────
PLAY_PROBABILITY = {
    "Out":          0.00,
    "Doubtful":     0.08,
    "Questionable": 0.52,
    "Probable":     0.93,
    "None":         0.98,
}

PRACTICE_TREND_PROB = {
    ("DNP",     "DNP"):     0.12,
    ("DNP",     "Limited"): 0.55,
    ("Limited", "Limited"): 0.72,
    ("DNP",     "Full"):    0.88,
    ("Limited", "Full"):    0.94,
    ("Full",    "Full"):    0.99,
}

# ── Output paths ──────────────────────────────────────────────────────────────
OUTPUT_DIR = "output"
