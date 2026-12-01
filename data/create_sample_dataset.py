"""
Synthetic Premier League Dataset Generator
==========================================
Generates a realistic synthetic Premier League match dataset covering 10 seasons
(Season 1 through Season 10), with 20 teams and 380 matches per season
(each team plays every other team home and away once).

The script uses seeded random number generation so results are reproducible.

Player availability columns added (v2):
  home_key_players_available  : number of key outfield players available (0–11)
  away_key_players_available  : number of key outfield players available (0–11)
  home_top_scorer_fit         : 1 if the home team's top scorer is fit, 0 if injured/suspended
  away_top_scorer_fit         : 1 if the away team's top scorer is fit, 0 if injured/suspended

Usage:
    python data/create_sample_dataset.py

Outputs:
    data/premier_league.csv
"""

import pathlib
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
SEED = 42
NUM_SEASONS = 10
TEAMS = [
    "Arsenal", "Aston Villa", "Bournemouth", "Brentford", "Brighton",
    "Burnley", "Chelsea", "Crystal Palace", "Everton", "Fulham",
    "Leeds United", "Leicester City", "Liverpool", "Manchester City",
    "Manchester United", "Newcastle United", "Nottingham Forest",
    "Southampton", "Tottenham", "West Ham",
]

# Team strength ratings (0–100) — used to shape realistic match probabilities
TEAM_STRENGTH = {
    "Arsenal": 82, "Aston Villa": 72, "Bournemouth": 60, "Brentford": 65,
    "Brighton": 68, "Burnley": 55, "Chelsea": 80, "Crystal Palace": 62,
    "Everton": 60, "Fulham": 63, "Leeds United": 61, "Leicester City": 64,
    "Liverpool": 88, "Manchester City": 94, "Manchester United": 78,
    "Newcastle United": 74, "Nottingham Forest": 60, "Southampton": 56,
    "Tottenham": 75, "West Ham": 68,
}

ROOT = pathlib.Path(__file__).resolve().parent
OUTPUT_CSV = ROOT / "premier_league.csv"


def _strength_with_noise(base: int, rng: np.random.Generator) -> float:
    """Add per-season variation to a team's base strength."""
    return base + rng.uniform(-8, 8)


def _simulate_match(
    home_str: float,
    away_str: float,
    rng: np.random.Generator,
) -> tuple[int, int]:
    """Simulate home and away goals given strength ratings.

    Home advantage is baked in by boosting the home strength by 6 points.
    Goals are drawn from a Poisson distribution whose λ is derived from
    relative strengths.
    """
    home_advantage = 6
    home_lambda = max(0.5, (home_str + home_advantage) / 35)
    away_lambda = max(0.5, away_str / 38)

    home_goals = int(rng.poisson(home_lambda))
    away_goals = int(rng.poisson(away_lambda))
    return home_goals, away_goals


def generate_season(
    season: int,
    start_date: pd.Timestamp,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Generate all 380 matches for one Premier League season."""
    rows = []

    # Give each team a slightly varied strength this season
    strengths = {t: _strength_with_noise(TEAM_STRENGTH[t], rng) for t in TEAMS}

    # Build fixture list: every pair plays home and away
    fixtures = []
    for i, home in enumerate(TEAMS):
        for j, away in enumerate(TEAMS):
            if i != j:
                fixtures.append((home, away))

    # Shuffle fixtures so they don't appear in a trivially ordered pattern
    rng.shuffle(fixtures)  # type: ignore[arg-type]

    # Assign match dates — roughly one matchday per week, 38 matchdays
    matchday_dates = pd.date_range(start_date, periods=38, freq="7D")
    fixtures_per_round = len(TEAMS) // 2  # 10 matches per matchday

    for round_idx, (home, away) in enumerate(fixtures):
        matchday = round_idx // fixtures_per_round
        match_date = matchday_dates[min(matchday, 37)]

        # --- Player availability ------------------------------------------
        # Key players available: 11 minus injuries/suspensions (0–3 missing)
        home_missing = int(rng.integers(0, 4))   # 0, 1, 2, or 3 key players out
        away_missing = int(rng.integers(0, 4))
        home_key_avail = 11 - home_missing
        away_key_avail = 11 - away_missing

        # Top scorer fit: ~85% chance they play (injury/suspension ~15%)
        home_top_fit = int(rng.random() > 0.15)
        away_top_fit = int(rng.random() > 0.15)

        # Player availability slightly adjusts effective strength
        home_str_adj = strengths[home] - home_missing * 1.5 - (1 - home_top_fit) * 3.0
        away_str_adj = strengths[away] - away_missing * 1.5 - (1 - away_top_fit) * 3.0

        hg, ag = _simulate_match(home_str_adj, away_str_adj, rng)
        if hg > ag:
            result = "H"
        elif hg < ag:
            result = "A"
        else:
            result = "D"

        rows.append({
            "Season": season,
            "Date": match_date,
            "HomeTeam": home,
            "AwayTeam": away,
            "FTHG": hg,
            "FTAG": ag,
            "FTR": result,
            "home_key_players_available": home_key_avail,
            "away_key_players_available": away_key_avail,
            "home_top_scorer_fit":        home_top_fit,
            "away_top_scorer_fit":        away_top_fit,
        })

    return pd.DataFrame(rows)


def main() -> None:
    rng = np.random.default_rng(SEED)

    all_seasons = []
    for season in range(1, NUM_SEASONS + 1):
        # Each season starts in August; first season = 2015-08-08
        start = pd.Timestamp(f"{2014 + season}-08-08")
        df = generate_season(season, start, rng)
        all_seasons.append(df)

    full_df = pd.concat(all_seasons, ignore_index=True)
    full_df = full_df.sort_values("Date").reset_index(drop=True)

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    full_df.to_csv(OUTPUT_CSV, index=False)

    print(f"Dataset written to: {OUTPUT_CSV}")
    print(f"Total matches: {len(full_df):,}")
    print(f"Seasons: {full_df['Season'].min()} – {full_df['Season'].max()}")
    result_counts = full_df["FTR"].value_counts()
    total = len(full_df)
    print(f"Result distribution:")
    for r, n in result_counts.items():
        print(f"  {r}: {n:,}  ({n/total:.1%})")


if __name__ == "__main__":
    main()
