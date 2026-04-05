"""
Kalman filter for tracking each WR's true underlying stat week-over-week.

Tracks two states per player:
  - target_share_hat    → estimated true target share
  - yards_per_game_hat  → estimated true receiving yards/game

Usage:
    from wr_prop_model.models.kalman import WRKalmanFilter, initialize_all_filters
"""

import numpy as np
import pandas as pd

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from wr_prop_model.config.settings import (
    KALMAN_Q_TARGET_SHARE, KALMAN_R_TARGET_SHARE,
    KALMAN_Q_YARDS, KALMAN_R_YARDS,
)


# ── Core filter class ─────────────────────────────────────────────────────────

class WRKalmanFilter:
    """
    1D scalar Kalman filter for a single WR's underlying stat.

    Equations:
      PREDICT:  x_pred = x_hat;  P_pred = P + Q
      UPDATE:   K = P_pred / (P_pred + R)
                x_hat = x_pred + K * (z - x_pred)
                P = (1 - K) * P_pred

    Parameters
    ----------
    x0  : initial estimate (prior season average)
    P0  : initial uncertainty (prior season variance)
    Q   : process noise  — how much the true stat drifts week-to-week
    R   : measurement noise — variance of a single game observation
    """

    def __init__(self, x0: float, P0: float, Q: float, R: float):
        self.x_hat = x0
        self.P = P0
        self.Q = Q
        self.R = R
        self.x_pred: float | None = None
        self.P_pred: float | None = None
        self.history: list[dict] = [
            {"week": 0, "x_hat": x0, "P": P0, "K": None, "z": None}
        ]

    def predict(self) -> None:
        """Project state forward (player ability drifts slightly each week)."""
        self.x_pred = self.x_hat
        self.P_pred = self.P + self.Q

    def update(self, z: float, week: int) -> tuple[float, float, float]:
        """
        Incorporate new observation z (this week's actual stat).
        Must call predict() first.
        """
        if self.P_pred is None:
            raise RuntimeError("Call predict() before update().")

        K = self.P_pred / (self.P_pred + self.R)
        self.x_hat = self.x_pred + K * (z - self.x_pred)
        self.P = (1 - K) * self.P_pred

        self.history.append({
            "week":  week,
            "x_hat": round(self.x_hat, 6),
            "P":     round(self.P, 8),
            "K":     round(K, 4),
            "z":     round(z, 4),
        })
        return self.x_hat, self.P, K

    def step(self, z: float, week: int) -> tuple[float, float, float]:
        """Predict + update in one call."""
        self.predict()
        return self.update(z, week)

    def get_estimate(self) -> tuple[float, float]:
        """Return (x_hat, P) — current best estimate and its uncertainty."""
        return self.x_hat, self.P

    def force_reset(self, new_x: float, new_P: float) -> None:
        """
        Hard-reset filter state — use after mid-season role changes
        (e.g. WR1 traded away, WR2 steps up).
        """
        self.x_hat = new_x
        self.P = new_P
        self.history.append({
            "week":  "RESET",
            "x_hat": round(new_x, 6),
            "P":     round(new_P, 8),
            "K":     None,
            "z":     None,
        })

    def history_df(self) -> pd.DataFrame:
        return pd.DataFrame(self.history)


# ── Calibration ───────────────────────────────────────────────────────────────

def calibrate_kalman_params(
    wr_weekly_df: pd.DataFrame,
    stat_col: str = "target_share",
) -> tuple[float, float]:
    """
    Estimate Q and R from historical WR weekly data.
      Q = median variance of week-to-week changes within a season (true drift)
      R = median variance of (observed - season_mean) across all player-games (noise)
    """
    q_list, r_list = [], []

    for player_id, grp in wr_weekly_df.groupby("player_id"):
        grp = grp.sort_values(["season", "week"])
        for season, s_grp in grp.groupby("season"):
            vals = s_grp[stat_col].dropna().values
            if len(vals) < 4:
                continue
            season_mean = vals.mean()
            diffs = np.diff(vals)
            q_list.append(float(np.var(diffs)))
            r_list.append(float(np.mean((vals - season_mean) ** 2)))

    Q = float(np.median(q_list)) if q_list else KALMAN_Q_TARGET_SHARE
    R = float(np.median(r_list)) if r_list else KALMAN_R_TARGET_SHARE
    print(f"  Calibrated Q={Q:.6f}, R={R:.6f} for '{stat_col}'")
    return Q, R


# ── Initialise all filters before the season ─────────────────────────────────

def initialize_all_filters(
    prior_season_df: pd.DataFrame,
    Q: float,
    R: float,
    stat_col: str = "target_share",
) -> dict[str, WRKalmanFilter]:
    """
    Create one WRKalmanFilter per WR, seeded from their prior season data.
    P0 = prior season variance (how consistent they were last year).

    Returns: {player_id: WRKalmanFilter}
    """
    filters: dict[str, WRKalmanFilter] = {}

    for player_id, grp in prior_season_df.groupby("player_id"):
        vals = grp[stat_col].dropna().values
        if len(vals) == 0:
            continue

        x0 = float(vals.mean())
        P0 = float(vals.var()) if len(vals) > 1 else R

        filters[str(player_id)] = WRKalmanFilter(x0=x0, P0=P0, Q=Q, R=R)

    print(f"  Initialised {len(filters)} Kalman filters for '{stat_col}'")
    return filters


# ── Weekly update after games are played ─────────────────────────────────────

def update_filters_after_game(
    filters: dict[str, WRKalmanFilter],
    weekly_results: pd.DataFrame,
    week: int,
    stat_col: str = "target_share",
) -> dict[str, dict]:
    """
    After each week's games, update every player's filter.
    Players who didn't play (injury/bye): predict only (uncertainty grows via Q).

    weekly_results: DataFrame with columns [player_id, <stat_col>]
    Returns: {player_id: {x_hat, P, played}}
    """
    updated: dict[str, dict] = {}

    for player_id, kf in filters.items():
        player_game = weekly_results[weekly_results["player_id"] == player_id]

        if player_game.empty:
            # Didn't play — uncertainty grows
            kf.predict()
            updated[player_id] = {
                "x_hat":  kf.x_pred,
                "P":      kf.P_pred,
                "played": False,
            }
        else:
            z = float(player_game[stat_col].values[0])
            x_hat, P, K = kf.step(z, week)
            updated[player_id] = {
                "x_hat":  x_hat,
                "P":      P,
                "K":      K,
                "played": True,
            }

    return updated


# ── Injury risk score ─────────────────────────────────────────────────────────

def build_injury_risk_score(
    player_id: str,
    injury_history_df: pd.DataFrame,
    snap_history_df: pd.DataFrame | None = None,
) -> float:
    """
    Compute a 0-1 injury risk score from historical injury report data.
    Higher = more likely to miss games this season.
    """
    player_inj = injury_history_df[injury_history_df["player_id"] == player_id]

    seasons = sorted(player_inj["season"].unique())[-3:]
    games_missed = []
    for s in seasons:
        out_weeks = player_inj[
            (player_inj["season"] == s) &
            (player_inj["report_status"].isin(["Out", "Doubtful"]))
        ]
        games_missed.append(len(out_weeks))
    avg_games_missed = sum(games_missed) / max(len(games_missed), 1)

    # Severe injury types
    severe_col = "primary_injury" if "primary_injury" in player_inj.columns else None
    if severe_col:
        severe_injuries = player_inj[
            player_inj[severe_col].str.contains(
                r"Hamstring|Knee|ACL|MCL|Achilles", na=False, case=False
            )
        ]
        severe_rate = len(severe_injuries) / max(len(player_inj), 1)
    else:
        severe_rate = 0.0

    # Snap load
    avg_snap_pct = 0.70
    if snap_history_df is not None and not snap_history_df.empty:
        player_snaps = snap_history_df[snap_history_df["player_id"] == player_id]
        if not player_snaps.empty:
            max_season = player_snaps["season"].max()
            recent = player_snaps[player_snaps["season"] == max_season]
            snap_col = "offense_pct" if "offense_pct" in recent.columns else None
            if snap_col:
                avg_snap_pct = float(recent[snap_col].mean())

    risk = (
        0.50 * min(avg_games_missed / 5.0, 1.0) +
        0.30 * severe_rate +
        0.20 * avg_snap_pct
    )
    return round(min(risk, 1.0), 3)
