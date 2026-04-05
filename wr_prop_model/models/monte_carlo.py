"""
Monte Carlo simulation for WR receiving yards and receptions props.

Includes:
  - Basic MC (Section 4)
  - Kalman-aware MC that uses filter uncertainty as sigma (Section 14)
  - Injury-adjusted MC (Section 15C)

Usage:
    from wr_prop_model.models.monte_carlo import monte_carlo_wr
"""

import numpy as np

from wr_prop_model.config.settings import (
    N_SIMS, DEFAULT_SIGMA_YDS, DEFAULT_SIGMA_REC, DEFAULT_ODDS,
    PLAY_PROBABILITY, PRACTICE_TREND_PROB,
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def american_to_prob(american_odds: float) -> float:
    """Convert American odds to implied probability (including vig)."""
    if american_odds < 0:
        return abs(american_odds) / (abs(american_odds) + 100)
    return 100 / (american_odds + 100)


def _profit_per_unit(odds: float) -> float:
    """Profit per 1 unit staked at given American odds."""
    return 100 / abs(odds) if odds < 0 else odds / 100


# ── Base Monte Carlo ──────────────────────────────────────────────────────────

def monte_carlo_wr(
    proj_yards: float,
    proj_rec: float,
    book_line_yds: float,
    book_line_rec: float,
    sigma_yds: float = DEFAULT_SIGMA_YDS,
    sigma_rec: float = DEFAULT_SIGMA_REC,
    n_sims: int = N_SIMS,
    odds: float = DEFAULT_ODDS,
) -> dict:
    """
    Simulate WR receiving yards and receptions n_sims times.
    Returns P(over), EV, edge, and percentile breakdown.
    """
    rng = np.random.default_rng()

    sim_yards = np.clip(rng.normal(proj_yards, sigma_yds, n_sims), 0, None)
    sim_rec   = np.clip(rng.normal(proj_rec,   sigma_rec,  n_sims), 0, None)

    p_over_yds = float(np.mean(sim_yards > book_line_yds))
    p_over_rec = float(np.mean(sim_rec   > book_line_rec))

    book_prob = american_to_prob(odds)
    profit    = _profit_per_unit(odds)

    ev_over_yds = (p_over_yds * profit) - ((1 - p_over_yds) * 1)
    ev_over_rec = (p_over_rec * profit) - ((1 - p_over_rec) * 1)

    return {
        "proj_yards":     round(proj_yards, 1),
        "proj_rec":       round(proj_rec, 2),
        "book_line_yds":  book_line_yds,
        "book_line_rec":  book_line_rec,
        "sigma_yds":      round(sigma_yds, 1),
        "sigma_rec":      round(sigma_rec, 2),
        "p_over_yds":     round(p_over_yds, 3),
        "p_under_yds":    round(1 - p_over_yds, 3),
        "p_over_rec":     round(p_over_rec, 3),
        "p_under_rec":    round(1 - p_over_rec, 3),
        "ev_over_yds":    round(ev_over_yds, 4),
        "ev_over_rec":    round(ev_over_rec, 4),
        "edge_yds":       round(p_over_yds - book_prob, 3),
        "edge_rec":       round(p_over_rec - book_prob, 3),
        "median_sim_yds": round(float(np.median(sim_yards)), 1),
        "p10_yds":        round(float(np.percentile(sim_yards, 10)), 1),
        "p90_yds":        round(float(np.percentile(sim_yards, 90)), 1),
    }


# ── Kalman-aware Monte Carlo ──────────────────────────────────────────────────

def monte_carlo_with_kalman(
    kf_yds,                  # WRKalmanFilter instance (yards)
    book_line_yds: float,
    book_line_rec: float,
    kf_rec=None,             # WRKalmanFilter instance (receptions), optional
    n_sims: int = N_SIMS,
    odds: float = DEFAULT_ODDS,
    sigma_floor_yds: float = 18.0,
    sigma_floor_rec: float = 1.5,
) -> dict:
    """
    Monte Carlo where sigma is derived from Kalman filter uncertainty (P).
    P is automatically wide early-season and tighter as more games accumulate.
    """
    x_hat_yds, P_yds = kf_yds.get_estimate()
    sigma_yds = max(np.sqrt(P_yds) * 8, sigma_floor_yds)

    if kf_rec is not None:
        x_hat_rec, P_rec = kf_rec.get_estimate()
        sigma_rec = max(np.sqrt(P_rec) * 3, sigma_floor_rec)
    else:
        x_hat_rec, sigma_rec = x_hat_yds * 0.07, DEFAULT_SIGMA_REC  # rough fallback

    result = monte_carlo_wr(
        proj_yards=x_hat_yds,
        proj_rec=x_hat_rec,
        book_line_yds=book_line_yds,
        book_line_rec=book_line_rec,
        sigma_yds=sigma_yds,
        sigma_rec=sigma_rec,
        n_sims=n_sims,
        odds=odds,
    )
    result["kalman_P_yds"] = round(P_yds, 4)
    return result


# ── Injury-adjusted Monte Carlo ───────────────────────────────────────────────

def monte_carlo_with_injury(
    proj_yards: float,
    proj_rec: float,
    book_line_yds: float,
    book_line_rec: float,
    p_play: float = 1.0,
    injury_risk: float = 0.0,
    sigma_yds: float = DEFAULT_SIGMA_YDS,
    sigma_rec: float = DEFAULT_SIGMA_REC,
    n_sims: int = N_SIMS,
    odds: float = DEFAULT_ODDS,
) -> dict:
    """
    Monte Carlo that explicitly models DNP probability.

    p_play      – probability the player actually suits up (from practice report)
    injury_risk – seasonal risk score (0-1) that widens sigma slightly
    """
    rng = np.random.default_rng()

    # Inflate sigma for injury-risk players
    sigma_yds_adj = sigma_yds * (1 + 0.15 * injury_risk)
    sigma_rec_adj = sigma_rec * (1 + 0.10 * injury_risk)

    # Each sim: does the player play?
    plays = rng.uniform(0, 1, n_sims) < p_play

    perf_yds = np.clip(rng.normal(proj_yards, sigma_yds_adj, n_sims), 0, None)
    perf_rec = np.clip(rng.normal(proj_rec,   sigma_rec_adj,  n_sims), 0, None)

    sim_yds = np.where(plays, perf_yds, 0.0)
    sim_rec = np.where(plays, perf_rec, 0.0)

    p_over_yds = float(np.mean(sim_yds > book_line_yds))
    p_over_rec = float(np.mean(sim_rec > book_line_rec))

    book_prob = american_to_prob(odds)
    profit    = _profit_per_unit(odds)

    ev_over_yds  = (p_over_yds * profit) - ((1 - p_over_yds) * 1)
    ev_under_yds = ((1 - p_over_yds) * profit) - (p_over_yds * 1)
    ev_over_rec  = (p_over_rec * profit) - ((1 - p_over_rec) * 1)
    ev_under_rec = ((1 - p_over_rec) * profit) - (p_over_rec * 1)

    return {
        "proj_yards":      round(proj_yards, 1),
        "proj_rec":        round(proj_rec, 2),
        "p_play":          round(p_play, 3),
        "injury_risk":     round(injury_risk, 3),
        "sigma_yds":       round(sigma_yds_adj, 1),
        "book_line_yds":   book_line_yds,
        "book_line_rec":   book_line_rec,
        "p_over_yds":      round(p_over_yds, 3),
        "p_under_yds":     round(1 - p_over_yds, 3),
        "p_over_rec":      round(p_over_rec, 3),
        "p_under_rec":     round(1 - p_over_rec, 3),
        "ev_over_yds":     round(ev_over_yds, 4),
        "ev_under_yds":    round(ev_under_yds, 4),
        "ev_over_rec":     round(ev_over_rec, 4),
        "ev_under_rec":    round(ev_under_rec, 4),
        "edge_yds":        round(p_over_yds - book_prob, 3),
        "median_sim_yds":  round(float(np.median(sim_yds)), 1),
        "p10_yds":         round(float(np.percentile(sim_yds, 10)), 1),
        "p90_yds":         round(float(np.percentile(sim_yds, 90)), 1),
    }


# ── Injury play-probability helpers ──────────────────────────────────────────

def get_play_prob(designation: str) -> float:
    """Convert official injury designation to play probability."""
    return PLAY_PROBABILITY.get(designation, 0.98)


def get_play_prob_from_practice_trend(thu_status: str, fri_status: str) -> float:
    """Estimate play probability from Thu→Fri practice trend."""
    return PRACTICE_TREND_PROB.get((thu_status, fri_status), 0.85)
