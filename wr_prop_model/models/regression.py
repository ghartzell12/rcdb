"""
XGBoost regression models for receiving yards and receptions.

Usage:
    from wr_prop_model.models.regression import train_models, project_player
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from wr_prop_model.config.settings import FEATURES, XGB_PARAMS


# ── Model training ────────────────────────────────────────────────────────────

def train_models(
    model_df: pd.DataFrame,
    features: list[str] = FEATURES,
    n_cv_splits: int = 5,
) -> tuple[XGBRegressor, XGBRegressor, dict]:
    """
    Train yards and receptions models with time-series CV.

    Returns:
        model_yds   – trained XGBRegressor for receiving yards
        model_rec   – trained XGBRegressor for receptions
        cv_results  – dict with avg MAE for each target
    """
    model_df = model_df.dropna(subset=features + ["receiving_yards", "receptions"]).copy()

    X = model_df[features]
    y_yds = model_df["receiving_yards"]
    y_rec = model_df["receptions"]

    tscv = TimeSeriesSplit(n_splits=n_cv_splits)

    # ── Yards model ──────────────────────────────────────────────────────────
    model_yds = XGBRegressor(**XGB_PARAMS)
    maes_yds = []
    for train_idx, test_idx in tscv.split(X):
        model_yds.fit(X.iloc[train_idx], y_yds.iloc[train_idx])
        preds = model_yds.predict(X.iloc[test_idx])
        maes_yds.append(mean_absolute_error(y_yds.iloc[test_idx], preds))
    print(f"Yards model — avg CV MAE: {np.mean(maes_yds):.1f} yds")

    # ── Receptions model ─────────────────────────────────────────────────────
    model_rec = XGBRegressor(**XGB_PARAMS)
    maes_rec = []
    for train_idx, test_idx in tscv.split(X):
        model_rec.fit(X.iloc[train_idx], y_rec.iloc[train_idx])
        preds = model_rec.predict(X.iloc[test_idx])
        maes_rec.append(mean_absolute_error(y_rec.iloc[test_idx], preds))
    print(f"Receptions model — avg CV MAE: {np.mean(maes_rec):.2f} rec")

    # Final retrain on all data
    model_yds.fit(X, y_yds)
    model_rec.fit(X, y_rec)

    cv_results = {
        "mae_yards":      round(float(np.mean(maes_yds)), 2),
        "mae_receptions": round(float(np.mean(maes_rec)), 3),
    }

    return model_yds, model_rec, cv_results


# ── Single-player projection ──────────────────────────────────────────────────

def project_player(
    features_dict: dict,
    model_yds: XGBRegressor,
    model_rec: XGBRegressor,
    feature_cols: list[str] = FEATURES,
) -> tuple[float, float]:
    """
    Generate receiving yards and receptions projections for one player.

    features_dict: dict with feature_name → value
    Returns: (proj_yards, proj_receptions)
    """
    x = np.array([features_dict.get(f, np.nan) for f in feature_cols]).reshape(1, -1)
    proj_yds = float(model_yds.predict(x)[0])
    proj_rec = float(model_rec.predict(x)[0])
    return max(proj_yds, 0.0), max(proj_rec, 0.0)


# ── Residual calibration (for sigma estimation) ───────────────────────────────

def calibrate_sigma(
    model: XGBRegressor,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> float:
    """
    Compute std of residuals on held-out data.
    Use this value as base_sigma in the Monte Carlo.
    """
    preds = model.predict(X_test)
    residuals = y_test.values - preds
    sigma = float(np.std(residuals))
    print(f"Calibrated sigma: {sigma:.1f}")
    return sigma


# ── Feature importance ────────────────────────────────────────────────────────

def feature_importance(
    model: XGBRegressor,
    feature_cols: list[str] = FEATURES,
) -> pd.DataFrame:
    imp = pd.DataFrame({
        "feature":    feature_cols,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)
    return imp


# ── Value-bet filter ──────────────────────────────────────────────────────────

def find_value(
    proj_df: pd.DataFrame,
    props_df: pd.DataFrame,
    threshold_yds: float = 8.0,
    threshold_rec: float = 0.6,
) -> pd.DataFrame:
    """
    Compare model projections to sportsbook lines.
    proj_df must have: player, proj_yards, proj_rec
    props_df must have: player, line_yards, line_rec
    """
    merged = proj_df.merge(props_df, on="player", how="inner")
    merged["edge_yds"] = merged["proj_yards"] - merged["line_yards"]
    merged["edge_rec"] = merged["proj_rec"] - merged["line_rec"]

    value_bets = merged[
        (abs(merged["edge_yds"]) > threshold_yds) |
        (abs(merged["edge_rec"]) > threshold_rec)
    ].copy()

    value_bets["bet_direction_yds"] = np.where(
        value_bets["edge_yds"] > threshold_yds,  "OVER",
        np.where(value_bets["edge_yds"] < -threshold_yds, "UNDER", "PASS"),
    )
    value_bets["bet_direction_rec"] = np.where(
        value_bets["edge_rec"] > threshold_rec,  "OVER",
        np.where(value_bets["edge_rec"] < -threshold_rec, "UNDER", "PASS"),
    )

    return value_bets.sort_values("edge_yds", key=abs, ascending=False)
