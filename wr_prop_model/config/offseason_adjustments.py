"""
Manual offseason adjustments per player.

Update each offseason after reading:
  - ESPN training camp hub
  - WalterFootball camp stock reports
  - Beat reporters on X (@CoachspeakIndex for snap %)
  - FantasyPros OTA/camp tracker

Format:
    player_id: {feature_key: multiplier_or_value}

Multiplier keys (applied to prior season rolling average):
    roll_target_share       – target share multiplier
    roll_air_yards_share    – air yards share multiplier
    roll_receiving_yards    – receiving yards/game multiplier
    roll_receptions         – receptions/game multiplier
    snap_pct_prior          – store observed PS snap % (not a model feature directly)
    sigma_multiplier        – inflate MC sigma for this player (e.g. injury return)
    rookie_target_share_est – for rookies: skip prior, use this direct estimate
    rookie_snap_pct_est     – for rookies: PS Game 1 snap % with starters
"""

# ── 2026 season template ───────────────────────────────────────────────────────
OFFSEASON_ADJUSTMENTS: dict[str, dict] = {

    # ── Example: WR2 → WR1 (WR1 departed in FA) ──────────────────────────────
    # Signal: beat report confirms working with first team; PS Game 1 snap 68%
    # "00-0035676": {
    #     "roll_target_share":    1.35,
    #     "roll_air_yards_share": 1.20,
    #     "roll_receiving_yards": 1.25,
    #     "snap_pct_prior":       0.68,
    # },

    # ── Example: WR lost primary QB → downgrade ───────────────────────────────
    # "00-0033921": {
    #     "roll_target_share":    0.85,
    #     "roll_receiving_yards": 0.80,
    # },

    # ── Example: WR returning from injury → widen sigma ──────────────────────
    # "00-0034855": {
    #     "roll_receiving_yards": 0.80,
    #     "sigma_multiplier":     1.25,
    # },

    # ── Example: Rookie Round 1 WR ────────────────────────────────────────────
    # Handle via build_positional_prior() + these overrides
    # "ROOKIE_2026_ID": {
    #     "rookie_target_share_est": 0.22,
    #     "rookie_snap_pct_est":     0.72,
    # },
}

# ── Coachspeak discount table ─────────────────────────────────────────────────
# Applied when converting qualitative intel to multipliers
COACHSPEAK_WEIGHTS = {
    "snap_data_confirms":     1.00,
    "beat_reporter_observed": 0.85,
    "coach_quote_plus_snaps": 1.00,
    "coach_says_wr1":         0.65,
    "next_step_quote":        0.35,
    "injury_return_player":   0.25,
    "in_great_shape":         0.00,
    "big_plans_no_snaps":     0.30,
    "unnamed_source":         0.70,
    "schefter_rapoport":      1.00,
}
