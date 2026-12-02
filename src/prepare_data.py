"""
Module 1 — Data Preparation
=============================
Loads the raw Premier League CSV, computes all pre-match features that are
known strictly before kickoff, and produces chronological train / validation /
hold-out CSV splits.

Pre-match features computed per fixture
-----------------------------------------
For each match, all features are derived from matches that occurred *before*
that fixture's date so there is no data leakage.

  home_form              : home team points from last 5 matches (all venues)
  away_form              : away team points from last 5 matches (all venues)
  form_diff              : home_form − away_form
  home_home_record       : home team win rate in home matches this season
  away_away_record       : away team win rate in away matches this season
  h2h_home_wins          : fraction of recent H2H meetings won by home team
  h2h_draws              : fraction of recent H2H meetings ending in a draw
  home_rest_days         : days since home team's previous match
  away_rest_days         : days since away team's previous match
  rest_diff              : home_rest_days − away_rest_days
  home_goals_scored_avg  : home team average goals scored in last 5 matches
  home_goals_conceded_avg: home team average goals conceded in last 5 matches
  away_goals_scored_avg  : away team average goals scored in last 5 matches
  away_goals_conceded_avg: away team average goals conceded in last 5 matches
  home_elo / away_elo    : Elo rating of each team before the match
  elo_diff               : home_elo + home advantage − away_elo
  home_ppg_long / away_ppg_long : points per game over the last 38 matches
  home_gd_long / away_gd_long   : goal difference per game over the last 38 matches

Target variable
---------------
  result : 'H' (home win), 'D' (draw), 'A' (away win)

Splits
------
  train      : all seasons up to and including third-to-last season
  validation : penultimate season
  holdout    : final season

Usage:
    python src/prepare_data.py

Outputs:
    data/processed/train.csv
    data/processed/validation.csv
    data/processed/holdout.csv
"""

import pathlib
import sys

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "premier_league.csv"
PROCESSED_DIR = ROOT / "data" / "processed"

FORM_WINDOW = 5      # number of recent matches to compute form over
H2H_WINDOW = 10     # max number of recent H2H meetings to consider
LONG_WINDOW = 38    # one season of matches for long-run strength features

ELO_START = 1500.0
ELO_K = 20.0
ELO_HOME_ADV = 60.0

RATING_COLS = [
    "home_elo", "away_elo", "elo_diff",
    "home_ppg_long", "away_ppg_long",
    "home_gd_long", "away_gd_long",
]

MANAGERS_CSV = ROOT / "data" / "managers.csv"
NEW_MANAGER_GAMES = 10     # "new manager" = fewer than this many league games in charge
MANAGER_PPG_PRIOR = 1.35   # league-average points per game, used to steady small samples
MANAGER_PPG_WEIGHT = 10    # how many games' worth of weight the prior gets

MANAGER_COLS = [
    "home_mgr_games", "away_mgr_games",
    "home_mgr_new", "away_mgr_new",
    "home_mgr_ppg", "away_mgr_ppg",
    "home_mgr_exp", "away_mgr_exp",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _points_from_result(result: str, perspective: str) -> int:
    """Return points (3 / 1 / 0) from the perspective of a given role.

    Parameters
    ----------
    result      : 'H', 'D', or 'A'
    perspective : 'home' or 'away'
    """
    if result == "D":
        return 1
    if result == "H":
        return 3 if perspective == "home" else 0
    # result == "A"
    return 3 if perspective == "away" else 0


def _goals_for(row: pd.Series, team: str) -> int:
    if row["HomeTeam"] == team:
        return int(row["FTHG"])
    return int(row["FTAG"])


def _goals_against(row: pd.Series, team: str) -> int:
    if row["HomeTeam"] == team:
        return int(row["FTAG"])
    return int(row["FTHG"])


def _team_result(row: pd.Series, team: str) -> str:
    """Return 'W', 'D', or 'L' from the given team's perspective."""
    if row["FTR"] == "D":
        return "D"
    if (row["FTR"] == "H" and row["HomeTeam"] == team) or \
       (row["FTR"] == "A" and row["AwayTeam"] == team):
        return "W"
    return "L"


# ---------------------------------------------------------------------------
# Long-run team strength: Elo rating + last-season points / goal difference
# ---------------------------------------------------------------------------

class TeamRatings:
    """Track each team's Elo rating and long-run results, match by match.

    Short-term form (last 5 games) is very noisy. These ratings capture how
    strong a team is over a longer period, which is the main driver of
    results.
    """

    def __init__(self) -> None:
        self.elo: dict[str, float] = {}
        self.history: dict[str, list[tuple[int, int]]] = {}  # (points, goal diff)

    def features(self, home: str, away: str) -> dict[str, float]:
        """Pre-match rating features for a fixture (uses only past matches)."""
        h_elo = self.elo.get(home, ELO_START)
        a_elo = self.elo.get(away, ELO_START)
        out = {
            "home_elo": h_elo,
            "away_elo": a_elo,
            "elo_diff": h_elo + ELO_HOME_ADV - a_elo,
        }
        for side, team in (("home", home), ("away", away)):
            recent = self.history.get(team, [])[-LONG_WINDOW:]
            out[f"{side}_ppg_long"] = float(np.mean([p for p, _ in recent])) if recent else np.nan
            out[f"{side}_gd_long"] = float(np.mean([g for _, g in recent])) if recent else np.nan
        return out

    def update(self, home: str, away: str, home_goals: int, away_goals: int) -> None:
        """Update ratings after a match has been played."""
        h_elo = self.elo.get(home, ELO_START)
        a_elo = self.elo.get(away, ELO_START)
        expected = 1 / (1 + 10 ** (-(h_elo + ELO_HOME_ADV - a_elo) / 400))
        gd = home_goals - away_goals
        actual = 1.0 if gd > 0 else 0.5 if gd == 0 else 0.0
        margin = np.log(abs(gd) + 1) + 1 if gd else 1.0
        change = ELO_K * margin * (actual - expected)
        self.elo[home] = h_elo + change
        self.elo[away] = a_elo - change

        home_pts = 3 if gd > 0 else 1 if gd == 0 else 0
        away_pts = 3 if gd < 0 else 1 if gd == 0 else 0
        self.history.setdefault(home, []).append((home_pts, gd))
        self.history.setdefault(away, []).append((away_pts, -gd))


def build_ratings(df: pd.DataFrame) -> TeamRatings:
    """Replay every match in date order and return the final ratings."""
    ratings = TeamRatings()
    for r in df.sort_values("Date").itertuples():
        ratings.update(r.HomeTeam, r.AwayTeam, int(r.FTHG), int(r.FTAG))
    return ratings


# ---------------------------------------------------------------------------
# Managers: who is in charge, for how long, and how well they are doing
# ---------------------------------------------------------------------------

def load_managers(path: pathlib.Path = MANAGERS_CSV) -> pd.DataFrame:
    """Manager spells (Manager, Club, From, Until, Caretaker). Empty if missing."""
    if not path.exists():
        return pd.DataFrame(columns=["Manager", "Club", "From", "Until", "Caretaker"])
    spells = pd.read_csv(path, keep_default_na=False)
    spells["From"] = pd.to_datetime(spells["From"])
    spells["Until"] = pd.to_datetime(spells["Until"].replace("", None))
    return spells.sort_values("From").reset_index(drop=True)


class ManagerStats:
    """Track each manager's league record, match by match.

    Only matches inside the dataset count, so a manager's experience before
    2005/06 (or outside the Premier League) is not included.
    """

    def __init__(self, spells: pd.DataFrame) -> None:
        # Per club: spell start dates (sorted) plus the matching rows, so the
        # manager on any date is found with a fast binary search.
        self.by_club = {
            club: (grp["From"].to_numpy(dtype="datetime64[ns]"), grp.to_dict("records"))
            for club, grp in spells.sort_values("From").groupby("Club")
        }
        self.club_games: dict[tuple[str, str], int] = {}     # (manager, club) -> games
        self.club_points: dict[tuple[str, str], int] = {}
        self.club_results: dict[tuple[str, str], list[str]] = {}  # W/D/L in order
        self.total_games: dict[str, int] = {}                 # manager -> all PL games

    def manager_on(self, club: str, when: pd.Timestamp) -> dict | None:
        """The manager in charge of a club on a date (the latest spell started by then)."""
        entry = self.by_club.get(club)
        if entry is None:
            return None
        starts, rows = entry
        i = int(np.searchsorted(starts, np.datetime64(pd.Timestamp(when), "ns"), side="right")) - 1
        if i < 0:
            return None
        row = rows[i]
        return {"name": row["Manager"], "from": row["From"], "caretaker": bool(row["Caretaker"])}

    def features(self, home: str, away: str, when: pd.Timestamp) -> dict[str, float]:
        out: dict[str, float] = {}
        for side, club in (("home", home), ("away", away)):
            mgr = self.manager_on(club, when)
            if mgr is None:
                out.update({f"{side}_mgr_games": np.nan, f"{side}_mgr_new": np.nan,
                            f"{side}_mgr_ppg": np.nan, f"{side}_mgr_exp": np.nan})
                continue
            key = (mgr["name"], club)
            games = self.club_games.get(key, 0)
            points = self.club_points.get(key, 0)
            out[f"{side}_mgr_games"] = float(games)
            out[f"{side}_mgr_new"] = float(games < NEW_MANAGER_GAMES)
            out[f"{side}_mgr_ppg"] = (
                (points + MANAGER_PPG_PRIOR * MANAGER_PPG_WEIGHT) / (games + MANAGER_PPG_WEIGHT)
            )
            out[f"{side}_mgr_exp"] = float(self.total_games.get(mgr["name"], 0))
        return out

    def update(self, home: str, away: str, when: pd.Timestamp, home_goals: int, away_goals: int) -> None:
        gd = home_goals - away_goals
        for club, pts in ((home, 3 if gd > 0 else 1 if gd == 0 else 0),
                          (away, 3 if gd < 0 else 1 if gd == 0 else 0)):
            mgr = self.manager_on(club, when)
            if mgr is None:
                continue
            key = (mgr["name"], club)
            self.club_games[key] = self.club_games.get(key, 0) + 1
            self.club_points[key] = self.club_points.get(key, 0) + pts
            self.club_results.setdefault(key, []).append("W" if pts == 3 else "D" if pts == 1 else "L")
            self.total_games[mgr["name"]] = self.total_games.get(mgr["name"], 0) + 1

    def record(self, club: str, when: pd.Timestamp) -> dict | None:
        """Current manager's details for display: name, start date, games, points."""
        mgr = self.manager_on(club, when)
        if mgr is None:
            return None
        key = (mgr["name"], club)
        results = self.club_results.get(key, [])
        return {**mgr, "games": self.club_games.get(key, 0),
                "points": self.club_points.get(key, 0),
                "wins": results.count("W"), "draws": results.count("D"), "losses": results.count("L"),
                "last5": results[-5:],
                "pl_games": self.total_games.get(mgr["name"], 0)}


def build_manager_stats(df: pd.DataFrame, spells: pd.DataFrame | None = None) -> ManagerStats:
    """Replay every match in date order and return the managers' records."""
    stats = ManagerStats(load_managers() if spells is None else spells)
    for r in df.sort_values("Date").itertuples():
        stats.update(r.HomeTeam, r.AwayTeam, r.Date, int(r.FTHG), int(r.FTAG))
    return stats


# ---------------------------------------------------------------------------
# Core feature computation
# ---------------------------------------------------------------------------

def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add all pre-match feature columns to a sorted match DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Raw match data sorted chronologically. Must contain:
        Date, HomeTeam, AwayTeam, FTHG, FTAG, FTR, Season.

    Returns
    -------
    pd.DataFrame
        Original columns plus computed feature columns. Rows where features
        cannot be computed (e.g. the first few matches of a team's history)
        are retained with NaN so the caller can decide how to handle them.
    """
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    # Pre-allocate output columns
    feature_cols = [
        "home_form", "away_form", "form_diff",
        "home_home_record", "away_away_record",
        "h2h_home_wins", "h2h_draws",
        "home_rest_days", "away_rest_days", "rest_diff",
        "home_goals_scored_avg", "home_goals_conceded_avg",
        "away_goals_scored_avg", "away_goals_conceded_avg",
    ] + RATING_COLS + MANAGER_COLS
    for col in feature_cols:
        df[col] = np.nan

    ratings = TeamRatings()
    managers = ManagerStats(load_managers())

    for idx in range(len(df)):
        match = df.iloc[idx]
        date = match["Date"]
        home = match["HomeTeam"]
        away = match["AwayTeam"]
        season = match["Season"]

        # --- Long-run strength (Elo, last-38 points & goal diff) -------------
        for col, val in ratings.features(home, away).items():
            df.at[idx, col] = val
        ratings.update(home, away, int(match["FTHG"]), int(match["FTAG"]))

        # --- Manager: games in charge, new-manager flag, record, experience --
        for col, val in managers.features(home, away, date).items():
            df.at[idx, col] = val
        managers.update(home, away, date, int(match["FTHG"]), int(match["FTAG"]))

        # All prior matches (strictly before this match's date)
        prior = df.iloc[:idx]

        # --- Form: last FORM_WINDOW matches for each team (all venues) -------
        def _form(team: str) -> float:
            team_matches = prior[
                (prior["HomeTeam"] == team) | (prior["AwayTeam"] == team)
            ].tail(FORM_WINDOW)
            if len(team_matches) == 0:
                return np.nan
            pts = sum(
                _points_from_result(
                    r["FTR"],
                    "home" if r["HomeTeam"] == team else "away",
                )
                for _, r in team_matches.iterrows()
            )
            return float(pts)

        home_form = _form(home)
        away_form = _form(away)
        df.at[idx, "home_form"] = home_form
        df.at[idx, "away_form"] = away_form
        if not (np.isnan(home_form) or np.isnan(away_form)):
            df.at[idx, "form_diff"] = home_form - away_form

        # --- Goals averages (last FORM_WINDOW matches) -----------------------
        def _goal_avgs(team: str) -> tuple[float, float]:
            team_matches = prior[
                (prior["HomeTeam"] == team) | (prior["AwayTeam"] == team)
            ].tail(FORM_WINDOW)
            if len(team_matches) == 0:
                return np.nan, np.nan
            scored = [_goals_for(r, team) for _, r in team_matches.iterrows()]
            conceded = [_goals_against(r, team) for _, r in team_matches.iterrows()]
            return float(np.mean(scored)), float(np.mean(conceded))

        hgs, hgc = _goal_avgs(home)
        ags, agc = _goal_avgs(away)
        df.at[idx, "home_goals_scored_avg"] = hgs
        df.at[idx, "home_goals_conceded_avg"] = hgc
        df.at[idx, "away_goals_scored_avg"] = ags
        df.at[idx, "away_goals_conceded_avg"] = agc

        # --- Home/away record this season ------------------------------------
        season_prior = prior[prior["Season"] == season]

        def _home_win_rate(team: str) -> float:
            home_games = season_prior[season_prior["HomeTeam"] == team]
            if len(home_games) == 0:
                return np.nan
            return float((home_games["FTR"] == "H").mean())

        def _away_win_rate(team: str) -> float:
            away_games = season_prior[season_prior["AwayTeam"] == team]
            if len(away_games) == 0:
                return np.nan
            return float((away_games["FTR"] == "A").mean())

        df.at[idx, "home_home_record"] = _home_win_rate(home)
        df.at[idx, "away_away_record"] = _away_win_rate(away)

        # --- Head-to-head (last H2H_WINDOW meetings) -------------------------
        h2h = prior[
            ((prior["HomeTeam"] == home) & (prior["AwayTeam"] == away)) |
            ((prior["HomeTeam"] == away) & (prior["AwayTeam"] == home))
        ].tail(H2H_WINDOW)

        if len(h2h) == 0:
            df.at[idx, "h2h_home_wins"] = np.nan
            df.at[idx, "h2h_draws"] = np.nan
        else:
            home_wins = sum(
                1 for _, r in h2h.iterrows()
                if (r["FTR"] == "H" and r["HomeTeam"] == home) or
                   (r["FTR"] == "A" and r["AwayTeam"] == home)
            )
            draws = int((h2h["FTR"] == "D").sum())
            df.at[idx, "h2h_home_wins"] = home_wins / len(h2h)
            df.at[idx, "h2h_draws"] = draws / len(h2h)

        # --- Rest days -------------------------------------------------------
        def _last_match_date(team: str) -> pd.Timestamp | None:
            team_prior = prior[
                (prior["HomeTeam"] == team) | (prior["AwayTeam"] == team)
            ]
            if len(team_prior) == 0:
                return None
            return team_prior["Date"].max()

        last_home = _last_match_date(home)
        last_away = _last_match_date(away)

        home_rest = (date - last_home).days if last_home is not None else np.nan
        away_rest = (date - last_away).days if last_away is not None else np.nan
        df.at[idx, "home_rest_days"] = home_rest
        df.at[idx, "away_rest_days"] = away_rest
        if not (np.isnan(home_rest) or np.isnan(away_rest)):  # type: ignore[arg-type]
            df.at[idx, "rest_diff"] = home_rest - away_rest  # type: ignore[operator]

    return df


# ---------------------------------------------------------------------------
# Loading & cleaning
# ---------------------------------------------------------------------------

def load_and_clean(raw_path: pathlib.Path) -> pd.DataFrame:
    """Load raw CSV and apply cleaning + feature computation.

    Steps
    -----
    1. Parse Date.
    2. Sort chronologically.
    3. Compute pre-match features (Module-local function).
    4. Keep only rows where the minimum viable feature set is available
       (drop the very first few matches per team where no form exists yet).
    """
    df = pd.read_csv(raw_path)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    df = compute_features(df)

    # Drop rows where core features are still NaN (early-season matches)
    core_features = ["home_form", "away_form", "home_rest_days", "away_rest_days"]
    df = df.dropna(subset=core_features).reset_index(drop=True)

    # Ensure target column is named 'result'
    df = df.rename(columns={"FTR": "result"}) if "result" not in df.columns else df

    return df


# ---------------------------------------------------------------------------
# Chronological split
# ---------------------------------------------------------------------------

def chronological_split(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split chronologically by Season.

    Returns
    -------
    train       : all seasons up to and including third-to-last
    validation  : penultimate season
    holdout     : final season
    """
    # Only complete seasons are used. The season in progress stays in the raw
    # data (the app uses it for current form) but is not used for training or
    # testing, because a part-season would make the test score unreliable.
    counts = df.groupby("Season").size()
    complete = counts[counts >= 0.9 * counts.max()].index
    seasons = sorted(s for s in df["Season"].unique() if s in complete)

    if len(seasons) < 3:
        raise ValueError(
            f"Dataset spans only {len(seasons)} season(s); need at least 3 for "
            "train / validation / hold-out split."
        )

    holdout_season = seasons[-1]
    validation_season = seasons[-2]

    train = df[df["Season"] < validation_season].copy()
    validation = df[df["Season"] == validation_season].copy()
    holdout = df[df["Season"] == holdout_season].copy()

    return train, validation, holdout


# ---------------------------------------------------------------------------
# Summary printer
# ---------------------------------------------------------------------------

def print_summary(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    holdout: pd.DataFrame,
) -> None:
    """Print a human-readable summary of the three splits."""
    for name, split in [("train", train), ("validation", validation), ("holdout", holdout)]:
        seasons = sorted(split["Season"].unique())
        balance = split["result"].value_counts(normalize=True).sort_index()
        print(
            f"\n{'='*60}\n"
            f" Split      : {name}\n"
            f" Rows       : {len(split):,}\n"
            f" Seasons    : {seasons[0]}–{seasons[-1]}  ({len(seasons)} seasons)\n"
            f" Result distribution:\n"
            f"   H (home win) : {balance.get('H', 0):.1%}\n"
            f"   D (draw)     : {balance.get('D', 0):.1%}\n"
            f"   A (away win) : {balance.get('A', 0):.1%}"
        )
    print(f"\n{'='*60}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    if not RAW_CSV.exists():
        print(f"Raw CSV not found: {RAW_CSV}")
        print("Run `python data/create_sample_dataset.py` first.")
        sys.exit(1)

    print("\n" + "=" * 60)
    print(" Module 1 — Data Preparation")
    print("=" * 60)
    print(f"\n Loading raw data from: {RAW_CSV}")

    df = load_and_clean(RAW_CSV)
    print(f" Rows after feature computation and cleaning: {len(df):,}")

    train, validation, holdout = chronological_split(df)

    train.to_csv(PROCESSED_DIR / "train.csv", index=False)
    validation.to_csv(PROCESSED_DIR / "validation.csv", index=False)
    holdout.to_csv(PROCESSED_DIR / "holdout.csv", index=False)

    print_summary(train, validation, holdout)
    print(f"\n Data splits written to: {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
