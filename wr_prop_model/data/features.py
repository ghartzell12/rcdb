"""
Step 4 & 5: Feature engineering — rolling stats and defensive matchup metrics.

Usage:
    from wr_prop_model.data.features import build_features, build_def_matchup
"""

import numpy as np
import pandas as pd

from wr_prop_model.config.settings import ROLLING_WINDOW, FEATURES


# ── Rolling player features ───────────────────────────────────────────────────

def build_rolling_features(wr_df: pd.DataFrame, window: int = ROLLING_WINDOW) -> pd.DataFrame:
    """
    Compute lagged rolling averages for each player.
    shift(1) ensures we never leak current-week data into the feature.
    """
    df = wr_df.sort_values(["player_id", "season", "week"]).copy()

    roll_cols = [
        "targets", "receptions", "receiving_yards",
        "target_share", "air_yards_share", "wopr", "racr",
    ]

    for col in roll_cols:
        df[f"roll_{col}"] = (
            df.groupby("player_id")[col]
            .transform(lambda x: x.shift(1).rolling(window, min_periods=2).mean())
        )

    # Yards per target (efficiency proxy)
    df["ypr"] = df["receiving_yards"] / df["targets"].replace(0, np.nan)
    df["roll_ypr"] = (
        df.groupby("player_id")["ypr"]
        .transform(lambda x: x.shift(1).rolling(window, min_periods=2).mean())
    )

    return df


# ── Opponent defensive matchup ────────────────────────────────────────────────

def build_def_matchup(wr_df: pd.DataFrame, window: int = ROLLING_WINDOW) -> pd.DataFrame:
    """
    Build rolling yards-allowed-to-WR for each opposing defense.
    Returns a DataFrame that can be merged on [opponent_team, season, week].
    """
    def_stats = (
        wr_df.groupby(["opponent_team", "season", "week"])
        .agg(
            opp_rec_yds_allowed=("receiving_yards", "sum"),
            opp_targets_allowed=("targets", "sum"),
        )
        .reset_index()
        .sort_values(["opponent_team", "season", "week"])
    )

    def_stats["roll_opp_yds_allowed"] = (
        def_stats.groupby("opponent_team")["opp_rec_yds_allowed"]
        .transform(lambda x: x.shift(1).rolling(window, min_periods=2).mean())
    )

    return def_stats[["opponent_team", "season", "week", "roll_opp_yds_allowed"]]


# ── Implied team total from game lines ────────────────────────────────────────

def compute_implied_totals(lines_df: pd.DataFrame) -> pd.DataFrame:
    """
    Given a lines DataFrame with [home_team, away_team, game_total, home_spread],
    compute per-team implied totals.

    home_implied = (total / 2) - (spread / 2)
    away_implied = (total / 2) + (spread / 2)
    """
    lines = lines_df.copy()
    lines["home_implied"] = (lines["game_total"] / 2) - (lines["home_spread"] / 2)
    lines["away_implied"] = (lines["game_total"] / 2) + (lines["home_spread"] / 2)
    return lines


def merge_implied_totals(wr_df: pd.DataFrame, lines_df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge implied team totals into WR data.
    Assumes lines_df has: home_team, away_team, home_implied, away_implied.
    """
    home = lines_df[["home_team", "home_implied"]].rename(
        columns={"home_team": "recent_team", "home_implied": "team_implied_total"}
    )
    away = lines_df[["away_team", "away_implied"]].rename(
        columns={"away_team": "recent_team", "away_implied": "team_implied_total"}
    )
    team_totals = pd.concat([home, away], ignore_index=True)
    return wr_df.merge(team_totals, on="recent_team", how="left")


# ── Master build function ─────────────────────────────────────────────────────

def build_features(
    wr_df: pd.DataFrame,
    lines_df: pd.DataFrame | None = None,
    window: int = ROLLING_WINDOW,
) -> pd.DataFrame:
    """
    Full feature pipeline: rolling stats + matchup + optional game lines.
    Returns DataFrame ready for model training or inference.
    """
    wr = build_rolling_features(wr_df, window=window)

    def_matchup = build_def_matchup(wr_df, window=window)
    wr = wr.merge(def_matchup, on=["opponent_team", "season", "week"], how="left")

    if lines_df is not None:
        lines_df = compute_implied_totals(lines_df)
        wr = merge_implied_totals(wr, lines_df)

    return wr


# ── PFR composite rating ──────────────────────────────────────────────────────

def build_wr_composite_rating(
    wr_df: pd.DataFrame,
    pfr_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Build a composite WR quality rating (0-100 percentile) from free sources.
    Merges YPRR from PFR with EPA/WOPR from nfl_data_py.
    """
    from scipy.stats import percentileofscore

    df = wr_df.copy()

    # Per-player season averages for rating inputs
    rating_base = (
        df.groupby(["player_id", "season"])
        .agg(
            avg_epa=("receiving_epa", "mean"),
            avg_wopr=("wopr", "mean"),
            avg_racr=("racr", "mean"),
        )
        .reset_index()
    )

    if pfr_df is not None and "rec_yards_per_route_run" in pfr_df.columns:
        pfr_sub = pfr_df[["player_id", "season", "rec_yards_per_route_run"]].dropna()
        rating_base = rating_base.merge(pfr_sub, on=["player_id", "season"], how="left")

    # Percentile each metric within the WR population per season
    for col in ["avg_epa", "avg_wopr", "avg_racr"]:
        pct_col = f"{col}_pct"
        rating_base[pct_col] = rating_base.groupby("season")[col].transform(
            lambda x: x.rank(pct=True, na_option="keep") * 100
        )

    score_cols = [c for c in rating_base.columns if c.endswith("_pct")]
    rating_base["wr_composite_rating"] = rating_base[score_cols].mean(axis=1)

    return rating_base[["player_id", "season", "wr_composite_rating"]]
