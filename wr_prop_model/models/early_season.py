"""
Early-season (Weeks 1-4) feature building and Bayesian blending.

Usage:
    from wr_prop_model.models.early_season import (
        build_week1_features, blend_prior_with_current, get_sigma
    )
"""

import numpy as np
import pandas as pd

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from wr_prop_model.config.offseason_adjustments import OFFSEASON_ADJUSTMENTS


# ── Week 1: prior season baseline ────────────────────────────────────────────

def build_week1_features(
    player_id: str,
    prior_season_data: pd.DataFrame,
    offseason_adjustments: dict = OFFSEASON_ADJUSTMENTS,
) -> dict:
    """
    For Week 1, use the full prior season as the feature baseline.
    offseason_adjustments: encoded preseason intel per player_id.
    """
    prior = prior_season_data[prior_season_data["player_id"] == player_id]

    if prior.empty:
        return build_positional_prior(prior_season_data)

    features = {
        "roll_targets":          prior["targets"].mean(),
        "roll_receptions":       prior["receptions"].mean(),
        "roll_receiving_yards":  prior["receiving_yards"].mean(),
        "roll_target_share":     prior["target_share"].mean(),
        "roll_air_yards_share":  prior["air_yards_share"].mean(),
        "roll_wopr":             prior["wopr"].mean(),
        "roll_racr":             prior["racr"].mean(),
        "roll_ypr": (
            prior["receiving_yards"] / prior["targets"].replace(0, np.nan)
        ).mean(),
    }

    # Apply offseason adjustments (multipliers)
    adj = offseason_adjustments.get(player_id, {})
    for key, value in adj.items():
        if key in features and key not in ("snap_pct_prior", "sigma_multiplier",
                                            "rookie_target_share_est", "rookie_snap_pct_est"):
            features[key] *= value

    # Override with rookie estimates if present
    if "rookie_target_share_est" in adj:
        features["roll_target_share"] = adj["rookie_target_share_est"]
    if "rookie_snap_pct_est" in adj:
        features["snap_pct_est"] = adj["rookie_snap_pct_est"]

    return features


def build_positional_prior(
    prior_season_data: pd.DataFrame,
    target_share_override: float | None = None,
) -> dict:
    """
    For rookies or role-changing players with no prior data.
    Uses league-average WR profile as baseline.
    """
    wr_data = prior_season_data[prior_season_data.get("position", pd.Series()) == "WR"] \
        if "position" in prior_season_data.columns else prior_season_data
    league_avg = wr_data.mean(numeric_only=True)

    ts = target_share_override if target_share_override is not None else 0.08

    return {
        "roll_targets":         float(league_avg.get("targets", 5.0)),
        "roll_receptions":      float(league_avg.get("receptions", 3.5)),
        "roll_receiving_yards": float(league_avg.get("receiving_yards", 42.0)),
        "roll_target_share":    ts,
        "roll_air_yards_share": float(league_avg.get("air_yards_share", 0.09)),
        "roll_wopr":            float(league_avg.get("wopr", 0.35)),
        "roll_racr":            float(league_avg.get("racr", 0.85)),
        "roll_ypr":             float(
            league_avg.get("receiving_yards", 42.0)
            / max(league_avg.get("targets", 5.0), 1)
        ),
    }


# ── Weeks 2-4: Bayesian blending ─────────────────────────────────────────────

BLEND_WEIGHTS: dict[int, tuple[float, float]] = {
    1: (1.00, 0.00),
    2: (0.70, 0.30),
    3: (0.55, 0.45),
    4: (0.40, 0.60),
    5: (0.25, 0.75),
    6: (0.10, 0.90),
}


def blend_prior_with_current(
    prior_features: dict,
    current_stats: dict,
    week_num: int,
) -> dict:
    """
    Blend prior season baseline with accumulating current season data.

    Week 1: 100% prior
    Week 6+: 10% prior (rolling window takes over)
    """
    w_prior, w_current = BLEND_WEIGHTS.get(week_num, (0.10, 0.90))

    blended = {}
    for feature, prior_val in prior_features.items():
        current_val = current_stats.get(feature, prior_val)
        blended[feature] = (w_prior * prior_val) + (w_current * current_val)

    return blended


# ── Week-specific sigma inflation ─────────────────────────────────────────────

_SIGMA_INFLATION = {1: 1.20, 2: 1.10, 3: 1.05}


def get_sigma(
    week_num: int,
    base_sigma_yds: float = 32.0,
    base_sigma_rec: float = 2.3,
    player_id: str | None = None,
    adjustments: dict = OFFSEASON_ADJUSTMENTS,
) -> tuple[float, float]:
    """
    Return (sigma_yds, sigma_rec) inflated for early-week uncertainty.
    Additional inflation if player has sigma_multiplier in offseason adjustments.
    """
    inflation = _SIGMA_INFLATION.get(week_num, 1.0)

    adj = adjustments.get(player_id, {}) if player_id else {}
    player_mult = adj.get("sigma_multiplier", 1.0)

    sigma_yds = base_sigma_yds * inflation * player_mult
    sigma_rec = base_sigma_rec * inflation * player_mult
    return sigma_yds, sigma_rec


# ── PFR snap count scraper (preseason) ────────────────────────────────────────

def get_pfr_snap_counts(team_abbr: str, year: int, week: int | None = None):
    """
    Pull snap count data from Pro Football Reference.
    team_abbr: PFR 3-letter code (e.g. 'kan', 'phi', 'dal')
    """
    url = f"https://www.pro-football-reference.com/teams/{team_abbr}/{year}/game-snaps/"
    try:
        tables = pd.read_html(url)
        snaps = tables[0]
        # Fix multi-index columns if present
        if isinstance(snaps.columns, pd.MultiIndex):
            snaps.columns = [" ".join(c).strip() for c in snaps.columns]
        print(f"  Pulled snap counts for {team_abbr.upper()} {year}")
        return snaps
    except Exception as e:
        print(f"  Error pulling snaps for {team_abbr}: {e}")
        return None
