"""
Step 1 & 2: Pull historical WR game data and schedule/lines data.

Usage:
    python -m wr_prop_model.data.pull_data
"""

import nfl_data_py as nfl
import pandas as pd
import numpy as np
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from wr_prop_model.config.settings import TRAIN_YEARS, OUTPUT_DIR


WEEKLY_COLUMNS = [
    "player_id", "player_display_name", "position", "recent_team",
    "opponent_team", "season", "week", "season_type",
    "targets", "receptions", "receiving_yards", "receiving_air_yards",
    "receiving_yards_after_catch", "target_share", "air_yards_share",
    "wopr", "racr", "receiving_epa", "fantasy_points_ppr",
]


def pull_weekly_wr_data(years: list[int] = TRAIN_YEARS) -> pd.DataFrame:
    """Pull weekly WR stats from nfl_data_py and filter to REG season WRs."""
    print(f"Pulling weekly data for {years}...")
    weekly = nfl.import_weekly_data(years=years, columns=WEEKLY_COLUMNS)
    wr = weekly[
        (weekly["position"] == "WR") &
        (weekly["season_type"] == "REG")
    ].copy()
    print(f"  → {wr.shape[0]:,} WR-game rows, {wr['player_id'].nunique()} unique players")
    return wr


def pull_seasonal_wr_data(years: list[int] = TRAIN_YEARS) -> pd.DataFrame:
    """
    Pull full-season aggregates — used for Week 1 prior and Kalman init.
    nfl_data_py seasonal data has no position column, so we join from weekly.
    """
    print("Pulling seasonal data...")
    seasonal = nfl.import_seasonal_data(years=years)

    if "position" not in seasonal.columns:
        # Join position from weekly data
        weekly_ids = nfl.import_weekly_data(
            years=years, columns=["player_id", "position"]
        ).drop_duplicates("player_id")[["player_id", "position"]]
        seasonal = seasonal.merge(weekly_ids, on="player_id", how="left")

    wr = seasonal[seasonal["position"] == "WR"].copy()
    print(f"  → {wr.shape[0]:,} WR-season rows")
    return wr


def pull_pfr_advanced(years: list[int] = TRAIN_YEARS) -> pd.DataFrame:
    """Pull PFR advanced receiving stats (YPRR, drop rate, etc.)."""
    print("Pulling PFR advanced receiving stats...")
    try:
        # nfl_data_py ≥ 0.3 exposes import_pfr_advstats; older versions may not
        fn = getattr(nfl, "import_pfr_advstats", None)
        if fn is None:
            raise AttributeError("import_pfr_advstats not available in this nfl_data_py version")
        df = fn(years=years, s_type="rec")
        wr = df[df["position"] == "WR"].copy() if "position" in df.columns else df.copy()
        print(f"  → {wr.shape[0]:,} rows")
        return wr
    except Exception as e:
        print(f"  WARNING: PFR advstats failed ({e}). Returning empty DataFrame.")
        return pd.DataFrame()


def pull_injury_reports(years: list[int] = TRAIN_YEARS) -> pd.DataFrame:
    """Pull weekly NFL injury reports."""
    print("Pulling injury reports...")
    try:
        injuries = nfl.import_injuries(years=years)
        print(f"  → {injuries.shape[0]:,} injury report rows")
        return injuries
    except Exception as e:
        print(f"  WARNING: Injury data failed ({e}). Returning empty DataFrame.")
        return pd.DataFrame()


def pull_rosters(years: list[int] = TRAIN_YEARS) -> pd.DataFrame:
    """Pull rosters for player metadata (age, position, team)."""
    print("Pulling rosters...")
    rosters = nfl.import_rosters(years=years)
    print(f"  → {rosters.shape[0]:,} roster rows")
    return rosters


def save(df: pd.DataFrame, name: str) -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, f"{name}.parquet")
    df.to_parquet(path, index=False)
    print(f"  Saved → {path}")


def main():
    wr_weekly = pull_weekly_wr_data()
    wr_seasonal = pull_seasonal_wr_data()
    pfr_adv = pull_pfr_advanced()
    injuries = pull_injury_reports()
    rosters = pull_rosters()

    save(wr_weekly, "wr_weekly")
    save(wr_seasonal, "wr_seasonal")
    if not pfr_adv.empty:
        save(pfr_adv, "pfr_advanced")
    if not injuries.empty:
        save(injuries, "injuries")
    save(rosters, "rosters")

    print("\nAll data pulled successfully.")
    return wr_weekly, wr_seasonal


if __name__ == "__main__":
    main()
