"""
One-time training script: pull data, build features, train models,
calibrate Kalman filters, and persist everything to output/.

Usage:
    python -m wr_prop_model.pipeline.train
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from wr_prop_model.config.settings import FEATURES, OUTPUT_DIR, TRAIN_YEARS
from wr_prop_model.data.pull_data import (
    pull_weekly_wr_data, pull_seasonal_wr_data,
    pull_pfr_advanced, pull_injury_reports, save,
)
from wr_prop_model.data.features import build_features, build_wr_composite_rating
from wr_prop_model.models.regression import train_models, calibrate_sigma
from wr_prop_model.models.kalman import (
    WRKalmanFilter, calibrate_kalman_params, initialize_all_filters,
)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── 1. Pull raw data ──────────────────────────────────────────────────────
    print("─" * 60)
    print("STEP 1: Pulling raw data")
    print("─" * 60)
    wr_weekly  = pull_weekly_wr_data(years=TRAIN_YEARS)
    wr_seasonal = pull_seasonal_wr_data(years=TRAIN_YEARS)
    pfr_adv    = pull_pfr_advanced(years=TRAIN_YEARS)
    injuries   = pull_injury_reports(years=TRAIN_YEARS)

    save(wr_weekly,  "wr_weekly")
    save(wr_seasonal, "wr_seasonal")
    if not pfr_adv.empty:
        save(pfr_adv, "pfr_advanced")
    if not injuries.empty:
        save(injuries, "injuries")

    # ── 2. Build features ─────────────────────────────────────────────────────
    print("\n" + "─" * 60)
    print("STEP 2: Building features")
    print("─" * 60)
    wr_feat = build_features(wr_weekly)

    # Composite rating
    rating_df = build_wr_composite_rating(wr_weekly, pfr_adv if not pfr_adv.empty else None)
    wr_feat = wr_feat.merge(rating_df, on=["player_id", "season"], how="left")

    save(wr_feat, "wr_weekly_features")
    print(f"Features saved: {wr_feat.shape}")

    # ── 3. Train regression models ────────────────────────────────────────────
    print("\n" + "─" * 60)
    print("STEP 3: Training regression models")
    print("─" * 60)
    model_yds, model_rec, cv_results = train_models(wr_feat)
    print(f"CV results: {cv_results}")

    # Calibrate sigma from last-season holdout
    last_season = wr_feat["season"].max()
    holdout = wr_feat[wr_feat["season"] == last_season].dropna(subset=FEATURES)
    if len(holdout) > 50:
        sigma_yds = calibrate_sigma(model_yds, holdout[FEATURES], holdout["receiving_yards"])
        sigma_rec = calibrate_sigma(model_rec, holdout[FEATURES], holdout["receptions"])
    else:
        sigma_yds, sigma_rec = 32.0, 2.3
        print(f"Using default sigma: yds={sigma_yds}, rec={sigma_rec}")

    with open(os.path.join(OUTPUT_DIR, "model_yds.pkl"), "wb") as f:
        pickle.dump(model_yds, f)
    with open(os.path.join(OUTPUT_DIR, "model_rec.pkl"), "wb") as f:
        pickle.dump(model_rec, f)
    with open(os.path.join(OUTPUT_DIR, "sigma.pkl"), "wb") as f:
        pickle.dump({"sigma_yds": sigma_yds, "sigma_rec": sigma_rec}, f)
    print("Models persisted.")

    # ── 4. Calibrate and initialise Kalman filters ────────────────────────────
    print("\n" + "─" * 60)
    print("STEP 4: Calibrating Kalman filters")
    print("─" * 60)

    # Target share filters
    Q_tgt, R_tgt = calibrate_kalman_params(wr_weekly, stat_col="target_share")
    # Yards filters — use weekly data, calibrate on yards/game
    Q_yds, R_yds = calibrate_kalman_params(wr_weekly, stat_col="receiving_yards")

    # Seed from prior season (last year in training set)
    prior_season = wr_weekly[wr_weekly["season"] == last_season]

    kf_target_share = initialize_all_filters(prior_season, Q_tgt, R_tgt, "target_share")
    kf_yards        = initialize_all_filters(prior_season, Q_yds, R_yds, "receiving_yards")

    with open(os.path.join(OUTPUT_DIR, "kf_target_share.pkl"), "wb") as f:
        pickle.dump(kf_target_share, f)
    with open(os.path.join(OUTPUT_DIR, "kf_yards.pkl"), "wb") as f:
        pickle.dump(kf_yards, f)
    print("Kalman filters persisted.")

    print("\n" + "─" * 60)
    print("TRAINING COMPLETE")
    print(f"  MAE yards:      {cv_results['mae_yards']} yds")
    print(f"  MAE receptions: {cv_results['mae_receptions']} rec")
    print(f"  Sigma yards:    {sigma_yds:.1f} yds")
    print(f"  Sigma rec:      {sigma_rec:.2f} rec")
    print("─" * 60)


if __name__ == "__main__":
    main()
