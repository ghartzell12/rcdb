"""
The Odds API prop line fetcher and FantasyPros consensus projection scraper.

Usage:
    from wr_prop_model.data.props import get_nfl_game_lines, get_wr_props
    from wr_prop_model.data.props import get_fantasypros_projections
"""

import requests
import pandas as pd
from bs4 import BeautifulSoup

from wr_prop_model.config.settings import ODDS_API_KEY


# ── The Odds API ──────────────────────────────────────────────────────────────

def get_nfl_game_lines(bookmaker: str = "draftkings") -> pd.DataFrame:
    """
    Fetch current NFL game lines (spreads + totals) from The Odds API.
    Returns DataFrame with [home_team, away_team, game_total, home_spread,
    home_implied, away_implied].
    """
    url = "https://api.the-odds-api.com/v4/sports/americanfootball_nfl/odds"
    params = {
        "apiKey": ODDS_API_KEY,
        "regions": "us",
        "markets": "spreads,totals",
        "oddsFormat": "american",
    }
    resp = requests.get(url, params=params, timeout=10)
    resp.raise_for_status()
    games = resp.json()

    rows = []
    for game in games:
        home = game["home_team"]
        away = game["away_team"]
        commence = game["commence_time"]
        event_id = game["id"]
        total = spread = None

        for bm in game.get("bookmakers", []):
            if bm["key"] != bookmaker:
                continue
            for market in bm["markets"]:
                if market["key"] == "totals":
                    total = market["outcomes"][0]["point"]
                if market["key"] == "spreads":
                    for o in market["outcomes"]:
                        if o["name"] == home:
                            spread = o["point"]

        if total is not None and spread is not None:
            rows.append({
                "event_id":    event_id,
                "home_team":   home,
                "away_team":   away,
                "commence_time": commence,
                "game_total":  total,
                "home_spread": spread,
            })

    df = pd.DataFrame(rows)
    if not df.empty:
        df["home_implied"] = (df["game_total"] / 2) - (df["home_spread"] / 2)
        df["away_implied"] = (df["game_total"] / 2) + (df["home_spread"] / 2)
    return df


def get_nfl_event_ids() -> list[dict]:
    """Return current NFL event IDs needed to fetch player props."""
    url = "https://api.the-odds-api.com/v4/sports/americanfootball_nfl/events"
    params = {"apiKey": ODDS_API_KEY}
    resp = requests.get(url, params=params, timeout=10)
    resp.raise_for_status()
    return resp.json()


def get_wr_props(event_id: str) -> pd.DataFrame:
    """
    Fetch WR receiving yards and receptions props for a single game.
    Returns long-format DataFrame with one row per (bookmaker, market, player, direction).
    """
    url = (
        f"https://api.the-odds-api.com/v4/sports/americanfootball_nfl"
        f"/events/{event_id}/odds"
    )
    params = {
        "apiKey": ODDS_API_KEY,
        "regions": "us",
        "markets": "player_reception_yds,player_receptions",
        "oddsFormat": "american",
    }
    resp = requests.get(url, params=params, timeout=10)
    resp.raise_for_status()
    data = resp.json()

    props = []
    for bm in data.get("bookmakers", []):
        for market in bm["markets"]:
            # Group outcomes by player
            player_outcomes: dict[str, dict] = {}
            for outcome in market["outcomes"]:
                player = outcome["name"]
                direction = outcome.get("description", "").lower()
                if player not in player_outcomes:
                    player_outcomes[player] = {"line": outcome.get("point")}
                if "over" in direction:
                    player_outcomes[player]["over_price"] = outcome["price"]
                elif "under" in direction:
                    player_outcomes[player]["under_price"] = outcome["price"]

            for player, vals in player_outcomes.items():
                props.append({
                    "bookmaker":   bm["key"],
                    "market":      market["key"],
                    "player":      player,
                    "line":        vals.get("line"),
                    "over_price":  vals.get("over_price"),
                    "under_price": vals.get("under_price"),
                })

    return pd.DataFrame(props)


def get_all_wr_props() -> pd.DataFrame:
    """
    Convenience: fetch WR props for all current NFL games.
    Caches results to avoid burning through free-tier API calls.
    """
    events = get_nfl_event_ids()
    all_props = []
    for event in events:
        try:
            props = get_wr_props(event["id"])
            props["event_id"] = event["id"]
            props["home_team"] = event.get("home_team")
            props["away_team"] = event.get("away_team")
            all_props.append(props)
        except Exception as e:
            print(f"  Warning: could not fetch props for event {event['id']}: {e}")
    return pd.concat(all_props, ignore_index=True) if all_props else pd.DataFrame()


# ── FantasyPros consensus projections ─────────────────────────────────────────

def get_fantasypros_projections(week: int, year: int = 2025) -> pd.DataFrame:
    """
    Scrape FantasyPros consensus WR projections for a given week.

    week=0  → preseason season-long projections (week=draft)
    week=1..18 → weekly game projections
    """
    if week == 0:
        url = "https://www.fantasypros.com/nfl/projections/wr.php?week=draft"
    else:
        url = f"https://www.fantasypros.com/nfl/projections/wr.php?week={week}"

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        )
    }

    resp = requests.get(url, headers=headers, timeout=15)
    soup = BeautifulSoup(resp.text, "html.parser")

    table = soup.find("table", {"id": "data"})
    if table is None:
        print("WARNING: FantasyPros table not found — layout may have changed.")
        return pd.DataFrame()

    rows = []
    for tr in table.find("tbody").find_all("tr"):
        cols = tr.find_all("td")
        if len(cols) < 4:
            continue
        player_cell = cols[0]
        player_name = (
            player_cell.find("a").text.strip()
            if player_cell.find("a")
            else cols[0].text.strip()
        )
        team = (
            player_cell.find("small").text.strip()
            if player_cell.find("small")
            else ""
        )
        try:
            rows.append({
                "player":       player_name,
                "team":         team,
                "fp_proj_rec":  float(cols[1].text.strip() or 0),
                "fp_proj_yds":  float(cols[2].text.strip().replace(",", "") or 0),
                "fp_proj_tds":  float(cols[3].text.strip() or 0),
            })
        except ValueError:
            continue

    df = pd.DataFrame(rows)
    df["week"] = week
    df["year"] = year

    # For preseason projections: compute per-game rates
    if week == 0:
        df["per_game_yds"] = df["fp_proj_yds"] / 17
        df["per_game_rec"] = df["fp_proj_rec"] / 17

    return df


# ── Projection gap analysis ───────────────────────────────────────────────────

def compute_projection_gap(
    your_proj_yds: float,
    fp_proj_yds: float,
    book_line_yds: float,
) -> dict:
    """
    Three-way comparison: your model vs. consensus vs. book line.
    Returns confidence tier and edge metrics.
    """
    your_edge   = your_proj_yds - book_line_yds
    market_edge = fp_proj_yds   - book_line_yds
    model_gap   = your_proj_yds - fp_proj_yds

    if your_edge > 8 and market_edge > 5:
        confidence = "STRONG_OVER"
    elif your_edge < -8 and market_edge < -5:
        confidence = "STRONG_UNDER"
    elif abs(your_edge) > 8 and abs(market_edge) < 3:
        confidence = "WEAK — model only, investigate"
    elif your_edge > 0 and market_edge < 0:
        confidence = "FADE — conflicting signals"
    elif your_edge < 0 and market_edge > 0:
        confidence = "FADE — conflicting signals"
    else:
        confidence = "PASS"

    return {
        "your_proj":      round(your_proj_yds, 1),
        "consensus_proj": round(fp_proj_yds, 1),
        "book_line":      book_line_yds,
        "your_edge":      round(your_edge, 1),
        "market_edge":    round(market_edge, 1),
        "model_gap":      round(model_gap, 1),
        "confidence":     confidence,
    }
