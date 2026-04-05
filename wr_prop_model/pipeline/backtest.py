"""
Walk-forward backtest — never uses future data to train or evaluate.

Usage:
    python -m wr_prop_model.pipeline.backtest
"""

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from wr_prop_model.config.settings import FEATURES, XGB_PARAMS, OUTPUT_DIR
from wr_prop_model.models.monte_carlo import monte_carlo_wr, american_to_prob


def backtest(
    wr_df: pd.DataFrame,
    props_historical: pd.DataFrame | None = None,
    week_start: int = 5,
    sigma_yds: float = 32.0,
    sigma_rec: float = 2.3,
) -> pd.DataFrame:
    """
    Walk-forward backtest — train only on data before each game.
    Start from week_start to allow rolling window to fill.

    props_historical: if provided, must have [player, season, week, line_yds, line_rec]
    If not provided, compares projections to actual outcomes as a sanity check.

    Returns DataFrame with per-game results.
    """
    results = []

    for season in sorted(wr_df["season"].unique()):
        weeks = sorted(wr_df[wr_df["season"] == season]["week"].unique())

        for week in weeks:
            if week < week_start:
                continue

            # ── Train only on past data ───────────────────────────────────────
            train = wr_df[
                (wr_df["season"] < season) |
                ((wr_df["season"] == season) & (wr_df["week"] < week))
            ].dropna(subset=FEATURES + ["receiving_yards", "receptions"])

            if len(train) < 200:
                continue

            X_train = train[FEATURES]
            y_yds   = train["receiving_yards"]
            y_rec   = train["receptions"]

            model_yds = XGBRegressor(**XGB_PARAMS)
            model_rec = XGBRegressor(**XGB_PARAMS)
            model_yds.fit(X_train, y_yds)
            model_rec.fit(X_train, y_rec)

            # ── Current week actuals ──────────────────────────────────────────
            current = wr_df[
                (wr_df["season"] == season) & (wr_df["week"] == week)
            ].dropna(subset=FEATURES)

            if current.empty:
                continue

            for _, row in current.iterrows():
                X_player = row[FEATURES].values.reshape(1, -1)
                proj_yds = float(model_yds.predict(X_player)[0])
                proj_rec = float(model_rec.predict(X_player)[0])
                actual_yds = row["receiving_yards"]
                actual_rec = row["receptions"]

                row_result = {
                    "player_id":     row["player_id"],
                    "player":        row["player_display_name"],
                    "season":        season,
                    "week":          week,
                    "proj_yards":    round(proj_yds, 1),
                    "proj_rec":      round(proj_rec, 2),
                    "actual_yards":  actual_yds,
                    "actual_rec":    actual_rec,
                    "error_yards":   round(actual_yds - proj_yds, 1),
                    "error_rec":     round(actual_rec - proj_rec, 2),
                }

                # ── If historical props available, evaluate bet ────────────────
                if props_historical is not None:
                    player_props = props_historical[
                        (props_historical["player_id"] == row["player_id"]) &
                        (props_historical["season"] == season) &
                        (props_historical["week"] == week)
                    ]
                    if not player_props.empty:
                        line_yds = float(player_props["line_yds"].values[0])
                        line_rec = float(player_props["line_rec"].values[0])

                        mc = monte_carlo_wr(
                            proj_yards=proj_yds,
                            proj_rec=proj_rec,
                            book_line_yds=line_yds,
                            book_line_rec=line_rec,
                            sigma_yds=sigma_yds,
                            sigma_rec=sigma_rec,
                        )

                        bet_yds = "OVER" if mc["p_over_yds"] > 0.55 else (
                                  "UNDER" if mc["p_over_yds"] < 0.45 else "PASS")

                        row_result.update({
                            "line_yds":    line_yds,
                            "p_over_yds":  mc["p_over_yds"],
                            "ev_over_yds": mc["ev_over_yds"],
                            "bet_yds":     bet_yds,
                            "hit_yds":     (
                                (bet_yds == "OVER"  and actual_yds > line_yds) or
                                (bet_yds == "UNDER" and actual_yds < line_yds)
                            ) if bet_yds != "PASS" else None,
                        })

                results.append(row_result)

            print(f"  Season {season} Week {week:02d} — {len(current)} players evaluated")

    df = pd.DataFrame(results)
    return df


def summarize_backtest(bt_df: pd.DataFrame) -> dict:
    """Print and return key backtest metrics."""
    metrics = {}

    metrics["total_games"] = len(bt_df)
    metrics["mae_yards"]   = round(float(bt_df["error_yards"].abs().mean()), 1)
    metrics["mae_rec"]     = round(float(bt_df["error_rec"].abs().mean()), 2)

    if "hit_yds" in bt_df.columns:
        bets = bt_df[bt_df["bet_yds"] != "PASS"].dropna(subset=["hit_yds"])
        metrics["n_bets"]    = len(bets)
        metrics["hit_rate"]  = round(float(bets["hit_yds"].mean()), 3)
        metrics["avg_ev"]    = round(float(bets["ev_over_yds"].mean()), 4)
        # ROI: assume -110 juice, 1 unit per bet
        profit = bets["hit_yds"].apply(lambda h: 100/110 if h else -1).sum()
        metrics["roi"]       = round(profit / len(bets), 4)

    print("\n=== Backtest Summary ===")
    for k, v in metrics.items():
        print(f"  {k:20s}: {v}")

    return metrics


def main():
    parquet_path = os.path.join(OUTPUT_DIR, "wr_weekly_features.parquet")
    if not os.path.exists(parquet_path):
        print(f"Feature file not found: {parquet_path}")
        print("Run the data pipeline first: python -m wr_prop_model.data.pull_data")
        return

    wr_df = pd.read_parquet(parquet_path)
    print(f"Loaded {len(wr_df):,} rows for backtest")

    bt_df = backtest(wr_df, week_start=5)
    metrics = summarize_backtest(bt_df)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    bt_df.to_csv(os.path.join(OUTPUT_DIR, "backtest_results.csv"), index=False)
    print(f"\nBacktest results saved to {OUTPUT_DIR}/backtest_results.csv")

    return bt_df, metrics


if __name__ == "__main__":
    main()
