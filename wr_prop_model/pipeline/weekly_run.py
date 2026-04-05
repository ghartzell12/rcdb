"""
Full weekly workflow runner — runs Tue/Wed when lines open.

Steps:
  1. Load trained models and Kalman filter states
  2. Build current-week features (early season blending or rolling)
  3. Merge in game lines and implied totals
  4. Pull FantasyPros consensus projections
  5. Run XGBoost projection
  6. Run Monte Carlo (injury-adjusted)
  7. Compute projection gap vs. consensus
  8. Output value bets CSV

Usage:
    python -m wr_prop_model.pipeline.weekly_run --week 5 --season 2025
"""

import argparse
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from wr_prop_model.config.settings import (
    FEATURES, OUTPUT_DIR, N_SIMS, DEFAULT_ODDS,
    PLAY_PROBABILITY, EDGE_THRESHOLD_YDS, EDGE_THRESHOLD_REC,
    P_OVER_MIN, EV_MIN,
)
from wr_prop_model.models.regression import project_player
from wr_prop_model.models.monte_carlo import monte_carlo_with_injury, get_play_prob
from wr_prop_model.models.early_season import (
    build_week1_features, blend_prior_with_current, get_sigma, build_positional_prior,
)
from wr_prop_model.data.props import (
    get_nfl_game_lines, get_all_wr_props, get_fantasypros_projections,
    compute_projection_gap,
)
from wr_prop_model.data.features import build_features, build_def_matchup


def load_models():
    """Load persisted XGBoost models. Trains from scratch if not found."""
    import pickle

    yds_path = os.path.join(OUTPUT_DIR, "model_yds.pkl")
    rec_path = os.path.join(OUTPUT_DIR, "model_rec.pkl")

    if os.path.exists(yds_path) and os.path.exists(rec_path):
        with open(yds_path, "rb") as f:
            model_yds = pickle.load(f)
        with open(rec_path, "rb") as f:
            model_rec = pickle.load(f)
        print("Loaded persisted models.")
    else:
        print("No persisted models found. Train first via regression.py.")
        model_yds = model_rec = None

    return model_yds, model_rec


def load_kalman_filters():
    """Load persisted Kalman filter states."""
    import pickle

    kf_path_yds = os.path.join(OUTPUT_DIR, "kf_yards.pkl")
    kf_path_tgt = os.path.join(OUTPUT_DIR, "kf_target_share.pkl")

    kf_yds = kf_tgt = None
    if os.path.exists(kf_path_yds):
        with open(kf_path_yds, "rb") as f:
            kf_yds = pickle.load(f)
    if os.path.exists(kf_path_tgt):
        with open(kf_path_tgt, "rb") as f:
            kf_tgt = pickle.load(f)

    return kf_yds, kf_tgt


def build_current_week_features(
    wr_df: pd.DataFrame,
    current_season: int,
    current_week: int,
    prior_season_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build feature rows for each WR with a prop line this week.
    Uses early-season blending for weeks 1-5, rolling window for 6+.
    """
    # Build full feature set (rolling) from historical data
    wr_features = build_features(wr_df)

    if current_week <= 5:
        # Get any current-season rolling features (may be sparse)
        current_rows = wr_features[
            (wr_features["season"] == current_season) &
            (wr_features["week"] == current_week)
        ]

        updated_rows = []
        for player_id in current_rows["player_id"].unique():
            row = current_rows[current_rows["player_id"] == player_id].iloc[0].to_dict()

            # Build prior features
            prior_features = build_week1_features(
                player_id=player_id,
                prior_season_data=prior_season_df,
            )

            # Current rolling features (may be NaN early)
            current_stats = {
                k: row.get(k) for k in prior_features
                if pd.notna(row.get(k))
            }

            # Blend
            blended = blend_prior_with_current(prior_features, current_stats, current_week)
            row.update(blended)
            updated_rows.append(row)

        return pd.DataFrame(updated_rows) if updated_rows else current_rows

    else:
        # Week 6+: use rolling features directly
        return wr_features[
            (wr_features["season"] == current_season) &
            (wr_features["week"] == current_week)
        ]


def run_weekly_model(
    week: int,
    season: int,
    wr_df: pd.DataFrame,
    prior_season_df: pd.DataFrame,
    injury_df: pd.DataFrame | None = None,
    sigma_yds: float = 32.0,
    sigma_rec: float = 2.3,
) -> pd.DataFrame:
    """
    Full weekly pipeline returning a DataFrame of value bets.
    """
    print(f"\n=== Running model: Season {season} Week {week} ===\n")

    # ── 1. Load models ────────────────────────────────────────────────────────
    model_yds, model_rec = load_models()
    if model_yds is None:
        print("ERROR: No trained models. Run training first.")
        return pd.DataFrame()

    # ── 2. Build features ─────────────────────────────────────────────────────
    print("Building features...")
    current_features = build_current_week_features(wr_df, season, week, prior_season_df)
    print(f"  {len(current_features)} players with features")

    # ── 3. Pull game lines ────────────────────────────────────────────────────
    print("Fetching game lines...")
    try:
        lines = get_nfl_game_lines()
        print(f"  {len(lines)} games fetched")
    except Exception as e:
        print(f"  WARNING: Could not fetch lines ({e}). Continuing without implied totals.")
        lines = pd.DataFrame()

    # ── 4. Pull FantasyPros consensus ─────────────────────────────────────────
    print("Fetching FantasyPros consensus projections...")
    try:
        fp_proj = get_fantasypros_projections(week=week, year=season)
        print(f"  {len(fp_proj)} consensus projections fetched")
    except Exception as e:
        print(f"  WARNING: Could not fetch FantasyPros ({e}).")
        fp_proj = pd.DataFrame()

    # ── 5. Pull WR prop lines ─────────────────────────────────────────────────
    print("Fetching WR prop lines...")
    try:
        props = get_all_wr_props()
        # Pivot to get one line per player per market
        props_yds = props[props["market"] == "player_reception_yds"][
            ["player", "line"]
        ].groupby("player")["line"].median().reset_index().rename(columns={"line": "line_yds"})
        props_rec = props[props["market"] == "player_receptions"][
            ["player", "line"]
        ].groupby("player")["line"].median().reset_index().rename(columns={"line": "line_rec"})
        props_merged = props_yds.merge(props_rec, on="player", how="outer")
        print(f"  {len(props_merged)} players with prop lines")
    except Exception as e:
        print(f"  WARNING: Could not fetch props ({e}).")
        props_merged = pd.DataFrame()

    # ── 6. Injury designations ────────────────────────────────────────────────
    injury_status: dict[str, str] = {}
    if injury_df is not None and not injury_df.empty:
        week_inj = injury_df[
            (injury_df["season"] == season) & (injury_df["week"] == week)
        ]
        for _, row in week_inj.iterrows():
            pid = row.get("player_id", "")
            status = row.get("report_status", "None")
            injury_status[pid] = status

    # ── 7. Run projections + MC per player ────────────────────────────────────
    results = []

    for _, row in current_features.iterrows():
        player = row.get("player_display_name", "")
        player_id = row.get("player_id", "")

        # Skip if no prop line
        if not props_merged.empty:
            player_props = props_merged[
                props_merged["player"].str.lower().str.contains(
                    player.split()[-1].lower() if player else "", na=False
                )
            ]
        else:
            player_props = pd.DataFrame()

        if player_props.empty:
            continue

        line_yds = player_props["line_yds"].values[0] if "line_yds" in player_props.columns else None
        line_rec = player_props["line_rec"].values[0] if "line_rec" in player_props.columns else None

        if pd.isna(line_yds) or pd.isna(line_rec):
            continue

        # Build feature dict
        feat_dict = {f: row.get(f, np.nan) for f in FEATURES}
        if any(pd.isna(v) for v in feat_dict.values()):
            continue

        # Project
        proj_yds, proj_rec = project_player(feat_dict, model_yds, model_rec)

        # Injury adjustment
        p_play = get_play_prob(injury_status.get(player_id, "None"))

        # Sigma (inflate for early weeks)
        s_yds, s_rec = get_sigma(week, sigma_yds, sigma_rec, player_id)

        # Monte Carlo
        mc = monte_carlo_with_injury(
            proj_yards=proj_yds,
            proj_rec=proj_rec,
            book_line_yds=float(line_yds),
            book_line_rec=float(line_rec),
            p_play=p_play,
            sigma_yds=s_yds,
            sigma_rec=s_rec,
            n_sims=N_SIMS,
            odds=DEFAULT_ODDS,
        )

        # Consensus gap
        gap = {}
        if not fp_proj.empty:
            fp_match = fp_proj[
                fp_proj["player"].str.lower().str.contains(
                    player.split()[-1].lower() if player else "", na=False
                )
            ]
            if not fp_match.empty:
                fp_yds = fp_match["fp_proj_yds"].values[0]
                gap = compute_projection_gap(proj_yds, fp_yds, float(line_yds))

        results.append({
            "player":         player,
            "player_id":      player_id,
            "team":           row.get("recent_team", ""),
            "opponent":       row.get("opponent_team", ""),
            "proj_yards":     mc["proj_yards"],
            "proj_rec":       mc["proj_rec"],
            "book_line_yds":  mc["book_line_yds"],
            "book_line_rec":  mc["book_line_rec"],
            "p_play":         mc["p_play"],
            "p_over_yds":     mc["p_over_yds"],
            "p_under_yds":    mc["p_under_yds"],
            "p_over_rec":     mc["p_over_rec"],
            "p_under_rec":    mc["p_under_rec"],
            "ev_over_yds":    mc["ev_over_yds"],
            "ev_under_yds":   mc["ev_under_yds"],
            "ev_over_rec":    mc["ev_over_rec"],
            "ev_under_rec":   mc["ev_under_rec"],
            "edge_yds":       mc["edge_yds"],
            "sigma_yds":      mc["sigma_yds"],
            "p10_yds":        mc["p10_yds"],
            "p90_yds":        mc["p90_yds"],
            "consensus_confidence": gap.get("confidence", "N/A"),
            "your_vs_consensus":    gap.get("model_gap", None),
        })

    if not results:
        print("No value bets found — check data pipeline and API keys.")
        return pd.DataFrame()

    df = pd.DataFrame(results)

    # ── 8. Filter to value bets ───────────────────────────────────────────────
    value = df[
        ((df["p_over_yds"] > P_OVER_MIN) | (df["p_under_yds"] > P_OVER_MIN)) &
        ((df["ev_over_yds"] > EV_MIN) | (df["ev_under_yds"] > EV_MIN))
    ].copy()

    value["bet_direction_yds"] = np.where(
        value["p_over_yds"] > P_OVER_MIN, "OVER",
        np.where(value["p_under_yds"] > P_OVER_MIN, "UNDER", "PASS")
    )

    value = value.sort_values("ev_over_yds", ascending=False)

    # ── 9. Save outputs ───────────────────────────────────────────────────────
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    all_path   = os.path.join(OUTPUT_DIR, f"projections_week_{week}.csv")
    value_path = os.path.join(OUTPUT_DIR, f"value_bets_week_{week}.csv")
    df.to_csv(all_path, index=False)
    value.to_csv(value_path, index=False)

    print(f"\nAll projections  → {all_path}")
    print(f"Value bets ({len(value)}) → {value_path}")

    if not value.empty:
        print("\n── Top value bets ──────────────────────────────────────────────")
        display_cols = ["player", "team", "opponent", "proj_yards",
                        "book_line_yds", "p_over_yds", "ev_over_yds",
                        "bet_direction_yds", "consensus_confidence"]
        available = [c for c in display_cols if c in value.columns]
        print(value[available].head(10).to_string(index=False))

    return value


def main():
    parser = argparse.ArgumentParser(description="Run weekly WR prop model")
    parser.add_argument("--week",   type=int, required=True, help="NFL week number")
    parser.add_argument("--season", type=int, default=2025,  help="NFL season year")
    args = parser.parse_args()

    wr_path   = os.path.join(OUTPUT_DIR, "wr_weekly.parquet")
    seas_path = os.path.join(OUTPUT_DIR, "wr_seasonal.parquet")

    if not os.path.exists(wr_path):
        print("Data not found. Run: python -m wr_prop_model.data.pull_data")
        return

    wr_df          = pd.read_parquet(wr_path)
    prior_seas_df  = pd.read_parquet(seas_path) if os.path.exists(seas_path) else pd.DataFrame()

    inj_path = os.path.join(OUTPUT_DIR, "injuries.parquet")
    injury_df = pd.read_parquet(inj_path) if os.path.exists(inj_path) else None

    run_weekly_model(
        week=args.week,
        season=args.season,
        wr_df=wr_df,
        prior_season_df=prior_seas_df,
        injury_df=injury_df,
    )


if __name__ == "__main__":
    main()
