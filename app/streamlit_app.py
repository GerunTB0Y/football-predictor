"""
Module 6 — Streamlit Web UI Dashboard
=======================================
Interactive web dashboard for predicting Premier League match outcomes.

A user selects the home team and away team from dropdown menus. The app
looks up each team's recent statistics from the full historical dataset,
derives pre-match features, and passes them through the trained Random Forest
model to produce probabilities for home win, draw, and away win.

The dashboard is split into three audience-tailored tabs:
  1. ⚽ Football Fans      — visual result prediction, form badges, confidence
  2. 📊 Analysts           — stat comparison table, feature importance, goal trends
  3. 🧑‍🏫 Coaches            — scouting panel, rest advantage, H2H breakdown

Usage:
    streamlit run app/streamlit_app.py

Notes:
- Recent form, home/away record, H2H statistics, rest days, and goal averages
  are computed from the most recent data available in the dataset.
- Predictions are based on historical match data only.
  No betting odds or real-time statistics are used.
"""

import pathlib
import random
import sys

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "premier_league.csv"
MODELS_DIR = ROOT / "models"
SRC_DIR = ROOT / "src"

sys.path.insert(0, str(SRC_DIR))
from feature_engineering import FEATURE_COLS  # noqa: E402
from prepare_data import (  # noqa: E402
    FORM_WINDOW, H2H_WINDOW,
    _points_from_result, _goals_for, _goals_against,
    _team_result, build_ratings,
)


# ---------------------------------------------------------------------------
# Player Squad Data — synthetic but realistic rosters per team
# ---------------------------------------------------------------------------

# Each team has 11 players with position, name, shirt number.
# Last-match stats and availability are generated deterministically per team
# so they are consistent within a session but vary per team.

TEAM_SQUADS: dict[str, list[dict]] = {
    "Arsenal": [
        {"no": 1,  "name": "David Raya",         "pos": "GK"},
        {"no": 4,  "name": "Ben White",           "pos": "DEF"},
        {"no": 6,  "name": "Gabriel Magalhães",   "pos": "DEF"},
        {"no": 35, "name": "Oleksandr Zinchenko", "pos": "DEF"},
        {"no": 2,  "name": "William Saliba",      "pos": "DEF"},
        {"no": 29, "name": "Kai Havertz",         "pos": "MID"},
        {"no": 8,  "name": "Martin Ødegaard",     "pos": "MID"},
        {"no": 41, "name": "Declan Rice",         "pos": "MID"},
        {"no": 7,  "name": "Bukayo Saka",         "pos": "FWD"},
        {"no": 11, "name": "Gabriel Martinelli",  "pos": "FWD"},
        {"no": 9,  "name": "Gabriel Jesus",       "pos": "FWD"},
    ],
    "Aston Villa": [
        {"no": 1,  "name": "Emiliano Martínez",  "pos": "GK"},
        {"no": 5,  "name": "Tyrone Mings",        "pos": "DEF"},
        {"no": 3,  "name": "Lucas Digne",         "pos": "DEF"},
        {"no": 15, "name": "Ezri Konsa",          "pos": "DEF"},
        {"no": 2,  "name": "Matty Cash",          "pos": "DEF"},
        {"no": 7,  "name": "John McGinn",         "pos": "MID"},
        {"no": 8,  "name": "Douglas Luiz",        "pos": "MID"},
        {"no": 41, "name": "Youri Tielemans",     "pos": "MID"},
        {"no": 11, "name": "Leon Bailey",        "pos": "FWD"},
        {"no": 10, "name": "Emiliano Buendía",    "pos": "FWD"},
        {"no": 9,  "name": "Ollie Watkins",       "pos": "FWD"},
    ],
    "Bournemouth": [
        {"no": 1,  "name": "Neto",                "pos": "GK"},
        {"no": 5,  "name": "Lloyd Kelly",         "pos": "DEF"},
        {"no": 3,  "name": "Milos Kerkez",        "pos": "DEF"},
        {"no": 6,  "name": "Chris Mepham",        "pos": "DEF"},
        {"no": 2,  "name": "Adam Smith",          "pos": "DEF"},
        {"no": 8,  "name": "Philip Billing",      "pos": "MID"},
        {"no": 4,  "name": "Lewis Cook",          "pos": "MID"},
        {"no": 14, "name": "Ryan Christie",       "pos": "MID"},
        {"no": 7,  "name": "Marcus Tavernier",    "pos": "FWD"},
        {"no": 10, "name": "Dango Ouattara",      "pos": "FWD"},
        {"no": 9,  "name": "Dominic Solanke",     "pos": "FWD"},
    ],
    "Brentford": [
        {"no": 1,  "name": "Mark Flekken",        "pos": "GK"},
        {"no": 5,  "name": "Ethan Pinnock",       "pos": "DEF"},
        {"no": 3,  "name": "Rico Henry",          "pos": "DEF"},
        {"no": 6,  "name": "Ben Mee",             "pos": "DEF"},
        {"no": 2,  "name": "Kristoffer Ajer",     "pos": "DEF"},
        {"no": 8,  "name": "Mathias Jensen",      "pos": "MID"},
        {"no": 4,  "name": "Christian Nørgaard",  "pos": "MID"},
        {"no": 19, "name": "Josh Dasilva",        "pos": "MID"},
        {"no": 7,  "name": "Sergi Canós",         "pos": "FWD"},
        {"no": 10, "name": "Bryan Mbeumo",        "pos": "FWD"},
        {"no": 9,  "name": "Ivan Toney",          "pos": "FWD"},
    ],
    "Brighton": [
        {"no": 1,  "name": "Jason Steele",        "pos": "GK"},
        {"no": 5,  "name": "Lewis Dunk",          "pos": "DEF"},
        {"no": 3,  "name": "Pervis Estupiñán",    "pos": "DEF"},
        {"no": 6,  "name": "Adam Webster",        "pos": "DEF"},
        {"no": 2,  "name": "Tariq Lamptey",       "pos": "DEF"},
        {"no": 8,  "name": "Billy Gilmour",       "pos": "MID"},
        {"no": 4,  "name": "Pascal Groß",         "pos": "MID"},
        {"no": 20, "name": "Carlos Baleba",       "pos": "MID"},
        {"no": 7,  "name": "Kaoru Mitoma",        "pos": "FWD"},
        {"no": 10, "name": "Solly March",         "pos": "FWD"},
        {"no": 9,  "name": "Danny Welbeck",       "pos": "FWD"},
    ],
    "Burnley": [
        {"no": 1,  "name": "James Trafford",      "pos": "GK"},
        {"no": 5,  "name": "Jordan Beyer",        "pos": "DEF"},
        {"no": 3,  "name": "Charlie Taylor",      "pos": "DEF"},
        {"no": 6,  "name": "Dara O'Shea",         "pos": "DEF"},
        {"no": 2,  "name": "Connor Roberts",      "pos": "DEF"},
        {"no": 8,  "name": "Josh Cullen",         "pos": "MID"},
        {"no": 4,  "name": "Jack Cork",           "pos": "MID"},
        {"no": 14, "name": "Sander Berge",        "pos": "MID"},
        {"no": 7,  "name": "Anass Zaroury",       "pos": "FWD"},
        {"no": 10, "name": "Manuel Benson",       "pos": "FWD"},
        {"no": 9,  "name": "Lyle Foster",         "pos": "FWD"},
    ],
    "Chelsea": [
        {"no": 1,  "name": "Robert Sánchez",      "pos": "GK"},
        {"no": 5,  "name": "Benoit Badiashile",   "pos": "DEF"},
        {"no": 3,  "name": "Ben Chilwell",        "pos": "DEF"},
        {"no": 6,  "name": "Thiago Silva",        "pos": "DEF"},
        {"no": 2,  "name": "Reece James",         "pos": "DEF"},
        {"no": 8,  "name": "Enzo Fernández",      "pos": "MID"},
        {"no": 25, "name": "Moisés Caicedo",      "pos": "MID"},
        {"no": 14, "name": "Conor Gallagher",     "pos": "MID"},
        {"no": 7,  "name": "Raheem Sterling",     "pos": "FWD"},
        {"no": 10, "name": "Mykhailo Mudryk",     "pos": "FWD"},
        {"no": 9,  "name": "Nicolas Jackson",     "pos": "FWD"},
    ],
    "Crystal Palace": [
        {"no": 1,  "name": "Sam Johnstone",       "pos": "GK"},
        {"no": 5,  "name": "Marc Guéhi",          "pos": "DEF"},
        {"no": 3,  "name": "Tyrick Mitchell",     "pos": "DEF"},
        {"no": 6,  "name": "Joachim Andersen",    "pos": "DEF"},
        {"no": 2,  "name": "Daniel Muñoz",        "pos": "DEF"},
        {"no": 8,  "name": "Will Hughes",         "pos": "MID"},
        {"no": 4,  "name": "Cheick Doucouré",     "pos": "MID"},
        {"no": 14, "name": "Jefferson Lerma",     "pos": "MID"},
        {"no": 7,  "name": "Michael Olise",       "pos": "FWD"},
        {"no": 10, "name": "Eberechi Eze",        "pos": "FWD"},
        {"no": 9,  "name": "Jean-Philippe Mateta","pos": "FWD"},
    ],
    "Everton": [
        {"no": 1,  "name": "Jordan Pickford",     "pos": "GK"},
        {"no": 5,  "name": "Michael Keane",       "pos": "DEF"},
        {"no": 3,  "name": "Vitaliy Mykolenko",   "pos": "DEF"},
        {"no": 6,  "name": "James Tarkowski",     "pos": "DEF"},
        {"no": 2,  "name": "Séamus Coleman",      "pos": "DEF"},
        {"no": 8,  "name": "Amadou Onana",        "pos": "MID"},
        {"no": 4,  "name": "Idrissa Gueye",       "pos": "MID"},
        {"no": 14, "name": "James Garner",        "pos": "MID"},
        {"no": 7,  "name": "Dwight McNeil",       "pos": "FWD"},
        {"no": 10, "name": "Abdoulaye Doucouré",  "pos": "FWD"},
        {"no": 9,  "name": "Dominic Calvert-Lewin","pos": "FWD"},
    ],
    "Fulham": [
        {"no": 1,  "name": "Bernd Leno",          "pos": "GK"},
        {"no": 5,  "name": "Tim Ream",            "pos": "DEF"},
        {"no": 3,  "name": "Antonee Robinson",    "pos": "DEF"},
        {"no": 6,  "name": "Tosin Adarabioyo",    "pos": "DEF"},
        {"no": 2,  "name": "Kenny Tete",          "pos": "DEF"},
        {"no": 8,  "name": "João Palhinha",       "pos": "MID"},
        {"no": 4,  "name": "Harrison Reed",       "pos": "MID"},
        {"no": 14, "name": "Andreas Pereira",     "pos": "MID"},
        {"no": 7,  "name": "Harry Wilson",        "pos": "FWD"},
        {"no": 10, "name": "Bobby De Cordova-Reid","pos": "FWD"},
        {"no": 9,  "name": "Aleksandar Mitrović", "pos": "FWD"},
    ],
    "Leeds United": [
        {"no": 1,  "name": "Illan Meslier",       "pos": "GK"},
        {"no": 5,  "name": "Robin Koch",          "pos": "DEF"},
        {"no": 3,  "name": "Junior Firpo",        "pos": "DEF"},
        {"no": 6,  "name": "Liam Cooper",         "pos": "DEF"},
        {"no": 2,  "name": "Luke Ayling",         "pos": "DEF"},
        {"no": 8,  "name": "Adam Forshaw",        "pos": "MID"},
        {"no": 4,  "name": "Kalvin Phillips",     "pos": "MID"},
        {"no": 14, "name": "Mateusz Klich",       "pos": "MID"},
        {"no": 7,  "name": "Jack Harrison",       "pos": "FWD"},
        {"no": 10, "name": "Rodrigo Moreno",      "pos": "FWD"},
        {"no": 9,  "name": "Patrick Bamford",     "pos": "FWD"},
    ],
    "Leicester City": [
        {"no": 1,  "name": "Danny Ward",          "pos": "GK"},
        {"no": 5,  "name": "Jonny Evans",         "pos": "DEF"},
        {"no": 3,  "name": "Luke Thomas",         "pos": "DEF"},
        {"no": 6,  "name": "Wout Faes",           "pos": "DEF"},
        {"no": 2,  "name": "Ricardo Pereira",     "pos": "DEF"},
        {"no": 8,  "name": "Wilfred Ndidi",       "pos": "MID"},
        {"no": 4,  "name": "Boubakary Soumaré",   "pos": "MID"},
        {"no": 22, "name": "Kiernan Dewsbury-Hall","pos": "MID"},
        {"no": 7,  "name": "Harvey Barnes",       "pos": "FWD"},
        {"no": 10, "name": "Kelechi Iheanacho",   "pos": "FWD"},
        {"no": 9,  "name": "Jamie Vardy",         "pos": "FWD"},
    ],
    "Liverpool": [
        {"no": 1,  "name": "Alisson Becker",      "pos": "GK"},
        {"no": 5,  "name": "Ibrahima Konaté",     "pos": "DEF"},
        {"no": 3,  "name": "Andrew Robertson",    "pos": "DEF"},
        {"no": 6,  "name": "Virgil van Dijk",     "pos": "DEF"},
        {"no": 66, "name": "Trent Alexander-Arnold","pos": "DEF"},
        {"no": 8,  "name": "Harvey Elliott",      "pos": "MID"},
        {"no": 4,  "name": "Thiago Alcântara",    "pos": "MID"},
        {"no": 10, "name": "Alexis Mac Allister", "pos": "MID"},
        {"no": 7,  "name": "Luis Díaz",           "pos": "FWD"},
        {"no": 11, "name": "Mohamed Salah",       "pos": "FWD"},
        {"no": 9,  "name": "Darwin Núñez",        "pos": "FWD"},
    ],
    "Manchester City": [
        {"no": 31, "name": "Ederson",             "pos": "GK"},
        {"no": 5,  "name": "John Stones",         "pos": "DEF"},
        {"no": 3,  "name": "Rúben Dias",          "pos": "DEF"},
        {"no": 25, "name": "Manuel Akanji",       "pos": "DEF"},
        {"no": 2,  "name": "Kyle Walker",         "pos": "DEF"},
        {"no": 8,  "name": "Mateo Kovačić",       "pos": "MID"},
        {"no": 4,  "name": "Kevin De Bruyne",     "pos": "MID"},
        {"no": 16, "name": "Rodri",               "pos": "MID"},
        {"no": 7,  "name": "Phil Foden",          "pos": "FWD"},
        {"no": 10, "name": "Bernardo Silva",      "pos": "FWD"},
        {"no": 9,  "name": "Erling Haaland",      "pos": "FWD"},
    ],
    "Manchester United": [
        {"no": 1,  "name": "André Onana",         "pos": "GK"},
        {"no": 5,  "name": "Harry Maguire",       "pos": "DEF"},
        {"no": 3,  "name": "Luke Shaw",           "pos": "DEF"},
        {"no": 6,  "name": "Lisandro Martínez",   "pos": "DEF"},
        {"no": 2,  "name": "Diogo Dalot",         "pos": "DEF"},
        {"no": 8,  "name": "Bruno Fernandes",     "pos": "MID"},
        {"no": 4,  "name": "Scott McTominay",     "pos": "MID"},
        {"no": 14, "name": "Christian Eriksen",   "pos": "MID"},
        {"no": 7,  "name": "Jadon Sancho",        "pos": "FWD"},
        {"no": 10, "name": "Marcus Rashford",     "pos": "FWD"},
        {"no": 9,  "name": "Rasmus Højlund",      "pos": "FWD"},
    ],
    "Newcastle United": [
        {"no": 1,  "name": "Nick Pope",           "pos": "GK"},
        {"no": 5,  "name": "Fabian Schär",        "pos": "DEF"},
        {"no": 3,  "name": "Dan Burn",            "pos": "DEF"},
        {"no": 6,  "name": "Sven Botman",         "pos": "DEF"},
        {"no": 2,  "name": "Kieran Trippier",     "pos": "DEF"},
        {"no": 8,  "name": "Joelinton",           "pos": "MID"},
        {"no": 4,  "name": "Bruno Guimarães",     "pos": "MID"},
        {"no": 14, "name": "Sean Longstaff",      "pos": "MID"},
        {"no": 7,  "name": "Jacob Murphy",        "pos": "FWD"},
        {"no": 10, "name": "Anthony Gordon",      "pos": "FWD"},
        {"no": 9,  "name": "Alexander Isak",      "pos": "FWD"},
    ],
    "Nottingham Forest": [
        {"no": 1,  "name": "Matt Turner",         "pos": "GK"},
        {"no": 5,  "name": "Joe Worrall",         "pos": "DEF"},
        {"no": 3,  "name": "Harry Toffolo",       "pos": "DEF"},
        {"no": 6,  "name": "Scott McKenna",       "pos": "DEF"},
        {"no": 2,  "name": "Neco Williams",       "pos": "DEF"},
        {"no": 8,  "name": "Ryan Yates",          "pos": "MID"},
        {"no": 4,  "name": "Orel Mangala",        "pos": "MID"},
        {"no": 14, "name": "Morgan Gibbs-White",  "pos": "MID"},
        {"no": 7,  "name": "Callum Hudson-Odoi",  "pos": "FWD"},
        {"no": 10, "name": "Brennan Johnson",     "pos": "FWD"},
        {"no": 9,  "name": "Chris Wood",          "pos": "FWD"},
    ],
    "Southampton": [
        {"no": 1,  "name": "Gavin Bazunu",        "pos": "GK"},
        {"no": 5,  "name": "Jan Bednarek",        "pos": "DEF"},
        {"no": 3,  "name": "Romain Perraud",      "pos": "DEF"},
        {"no": 6,  "name": "Duje Caleta-Car",     "pos": "DEF"},
        {"no": 2,  "name": "Kyle Walker-Peters",  "pos": "DEF"},
        {"no": 8,  "name": "Ibrahima Diallo",     "pos": "MID"},
        {"no": 4,  "name": "James Ward-Prowse",   "pos": "MID"},
        {"no": 14, "name": "Stuart Armstrong",    "pos": "MID"},
        {"no": 7,  "name": "Sékou Mara",          "pos": "FWD"},
        {"no": 10, "name": "Che Adams",           "pos": "FWD"},
        {"no": 9,  "name": "Adam Armstrong",      "pos": "FWD"},
    ],
    "Tottenham": [
        {"no": 1,  "name": "Guglielmo Vicario",   "pos": "GK"},
        {"no": 5,  "name": "Cristian Romero",     "pos": "DEF"},
        {"no": 3,  "name": "Destiny Udogie",      "pos": "DEF"},
        {"no": 6,  "name": "Micky van de Ven",    "pos": "DEF"},
        {"no": 2,  "name": "Pedro Porro",         "pos": "DEF"},
        {"no": 8,  "name": "Yves Bissouma",       "pos": "MID"},
        {"no": 4,  "name": "Pape Matar Sarr",     "pos": "MID"},
        {"no": 10, "name": "James Maddison",      "pos": "MID"},
        {"no": 7,  "name": "Heung-min Son",       "pos": "FWD"},
        {"no": 21, "name": "Dejan Kulusevski",    "pos": "FWD"},
        {"no": 9,  "name": "Richarlison",         "pos": "FWD"},
    ],
    "West Ham": [
        {"no": 1,  "name": "Lukasz Fabianski",    "pos": "GK"},
        {"no": 5,  "name": "Kurt Zouma",          "pos": "DEF"},
        {"no": 3,  "name": "Aaron Cresswell",     "pos": "DEF"},
        {"no": 6,  "name": "Nayef Aguerd",        "pos": "DEF"},
        {"no": 2,  "name": "Ben Johnson",         "pos": "DEF"},
        {"no": 8,  "name": "Tomáš Souček",        "pos": "MID"},
        {"no": 19, "name": "Edson Álvarez",       "pos": "MID"},
        {"no": 14, "name": "Said Benrahma",       "pos": "MID"},
        {"no": 7,  "name": "Jarrod Bowen",        "pos": "FWD"},
        {"no": 10, "name": "Lucas Paquetá",       "pos": "FWD"},
        {"no": 9,  "name": "Michail Antonio",     "pos": "FWD"},
    ],
}

# Status options
_STATUS_FIT        = "✅ Fit"
_STATUS_INJURED    = "🤕 Injured"
_STATUS_SUSPENDED  = "🟥 Suspended"
_STATUS_DOUBTFUL   = "⚠️ Doubtful"


def _get_squad_data(team: str, seed: int) -> list[dict]:
    """Return player list with deterministic last-match stats and default availability."""
    rng = random.Random(seed)
    players = TEAM_SQUADS.get(team, [])
    result = []
    for p in players:
        pos = p["pos"]
        # Realistic rating range per position
        base = {"GK": 6.5, "DEF": 6.5, "MID": 6.8, "FWD": 7.0}[pos]
        rating = round(rng.uniform(base - 1.0, base + 2.0), 1)
        rating = min(10.0, max(4.0, rating))
        # Goals and assists more likely for FWD/MID
        goals   = rng.choices([0, 1, 2], weights=[70, 22, 8])[0] if pos in ("FWD", "MID") else 0
        assists = rng.choices([0, 1],    weights=[75, 25])[0]     if pos in ("FWD", "MID", "DEF") else 0
        # ~85% fit, 10% injured, 5% suspended/doubtful
        status = rng.choices(
            [_STATUS_FIT, _STATUS_INJURED, _STATUS_SUSPENDED, _STATUS_DOUBTFUL],
            weights=[85, 7, 4, 4],
        )[0]
        result.append({
            "no":      p["no"],
            "name":    p["name"],
            "pos":     pos,
            "rating":  rating,
            "goals":   goals,
            "assists": assists,
            "status":  status,
        })
    return result


# ---------------------------------------------------------------------------
# Data loading — cached so it only runs once per session
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner="Loading match data...")
def load_match_data() -> pd.DataFrame:
    """Load and sort the full match dataset."""
    df = pd.read_csv(DATA_FILE)
    df["Date"] = pd.to_datetime(df["Date"])
    return df.sort_values("Date").reset_index(drop=True)


@st.cache_resource(show_spinner="Loading model...")
def load_model_and_preprocessor():
    """Load and cache the trained model and preprocessing pipeline."""
    model = joblib.load(MODELS_DIR / "random_forest.joblib")
    preprocessor = joblib.load(MODELS_DIR / "preprocessor.joblib")
    return model, preprocessor


# ---------------------------------------------------------------------------
# Feature derivation for inference
# ---------------------------------------------------------------------------

def _compute_inference_features(
    df: pd.DataFrame,
    home_team: str,
    away_team: str,
    reference_date: pd.Timestamp,
) -> dict:
    """Compute pre-match features for a hypothetical fixture."""
    prior = df[df["Date"] < reference_date]
    season = df["Season"].max()

    def _form(team: str) -> float:
        team_matches = prior[
            (prior["HomeTeam"] == team) | (prior["AwayTeam"] == team)
        ].tail(FORM_WINDOW)
        if len(team_matches) == 0:
            return np.nan
        pts = sum(
            _points_from_result(
                r["FTR"], "home" if r["HomeTeam"] == team else "away"
            )
            for _, r in team_matches.iterrows()
        )
        return float(pts)

    def _goal_avgs(team: str) -> tuple[float, float]:
        team_matches = prior[
            (prior["HomeTeam"] == team) | (prior["AwayTeam"] == team)
        ].tail(FORM_WINDOW)
        if len(team_matches) == 0:
            return np.nan, np.nan
        scored = [_goals_for(r, team) for _, r in team_matches.iterrows()]
        conceded = [_goals_against(r, team) for _, r in team_matches.iterrows()]
        return float(np.mean(scored)), float(np.mean(conceded))

    def _home_win_rate(team: str) -> float:
        season_prior = prior[prior["Season"] == season]
        home_games = season_prior[season_prior["HomeTeam"] == team]
        if len(home_games) == 0:
            return np.nan
        return float((home_games["FTR"] == "H").mean())

    def _away_win_rate(team: str) -> float:
        season_prior = prior[prior["Season"] == season]
        away_games = season_prior[season_prior["AwayTeam"] == team]
        if len(away_games) == 0:
            return np.nan
        return float((away_games["FTR"] == "A").mean())

    def _h2h() -> tuple[float, float]:
        h2h = prior[
            ((prior["HomeTeam"] == home_team) & (prior["AwayTeam"] == away_team)) |
            ((prior["HomeTeam"] == away_team) & (prior["AwayTeam"] == home_team))
        ].tail(H2H_WINDOW)
        if len(h2h) == 0:
            return np.nan, np.nan
        home_wins = sum(
            1 for _, r in h2h.iterrows()
            if (r["FTR"] == "H" and r["HomeTeam"] == home_team) or
               (r["FTR"] == "A" and r["AwayTeam"] == home_team)
        )
        draws = int((h2h["FTR"] == "D").sum())
        return home_wins / len(h2h), draws / len(h2h)

    def _rest_days(team: str) -> float:
        team_prior = prior[
            (prior["HomeTeam"] == team) | (prior["AwayTeam"] == team)
        ]
        if len(team_prior) == 0:
            return np.nan
        last_date = team_prior["Date"].max()
        return float((reference_date - last_date).days)

    def _last5_results(team: str) -> list[str]:
        """Return last 5 results as W/D/L strings from the team's perspective."""
        team_matches = prior[
            (prior["HomeTeam"] == team) | (prior["AwayTeam"] == team)
        ].tail(FORM_WINDOW)
        results = []
        for _, r in team_matches.iterrows():
            results.append(_team_result(r, team))
        return results

    def _h2h_records() -> list[dict]:
        """Return last H2H_WINDOW meetings as list of dicts."""
        h2h = prior[
            ((prior["HomeTeam"] == home_team) & (prior["AwayTeam"] == away_team)) |
            ((prior["HomeTeam"] == away_team) & (prior["AwayTeam"] == home_team))
        ].tail(H2H_WINDOW)
        records = []
        for _, r in h2h.iterrows():
            records.append({
                "date": str(r["Date"])[:10],
                "home": r["HomeTeam"],
                "away": r["AwayTeam"],
                "score": f"{int(r['FTHG'])}–{int(r['FTAG'])}",
                "result": r["FTR"],
            })
        return records

    def _goal_trend(team: str) -> list[tuple[int, int]]:
        """Return (scored, conceded) for each of last FORM_WINDOW matches."""
        team_matches = prior[
            (prior["HomeTeam"] == team) | (prior["AwayTeam"] == team)
        ].tail(FORM_WINDOW)
        trend = []
        for _, r in team_matches.iterrows():
            trend.append((_goals_for(r, team), _goals_against(r, team)))
        return trend

    home_form = _form(home_team)
    away_form = _form(away_team)
    form_diff = (home_form - away_form) if not (np.isnan(home_form) or np.isnan(away_form)) else np.nan

    hgs, hgc = _goal_avgs(home_team)
    ags, agc = _goal_avgs(away_team)

    home_home_record = _home_win_rate(home_team)
    away_away_record = _away_win_rate(away_team)
    h2h_home_wins, h2h_draws = _h2h()

    home_rest = _rest_days(home_team)
    away_rest = _rest_days(away_team)
    rest_diff = (home_rest - away_rest) if not (np.isnan(home_rest) or np.isnan(away_rest)) else np.nan

    rating_features = build_ratings(prior).features(home_team, away_team)

    return {
        **rating_features,
        # Core model features
        "home_form": home_form,
        "away_form": away_form,
        "form_diff": form_diff,
        "home_home_record": home_home_record,
        "away_away_record": away_away_record,
        "h2h_home_wins": h2h_home_wins,
        "h2h_draws": h2h_draws,
        "home_rest_days": home_rest,
        "away_rest_days": away_rest,
        "rest_diff": rest_diff,
        "home_goals_scored_avg": hgs,
        "home_goals_conceded_avg": hgc,
        "away_goals_scored_avg": ags,
        "away_goals_conceded_avg": agc,
        # Extended fields for enhanced UI
        "home_last5": _last5_results(home_team),
        "away_last5": _last5_results(away_team),
        "h2h_records": _h2h_records(),
        "home_goal_trend": _goal_trend(home_team),
        "away_goal_trend": _goal_trend(away_team),
    }


def predict(home_team: str, away_team: str, df: pd.DataFrame) -> tuple[float, float, float]:
    """Run the model and return (prob_home, prob_draw, prob_away)."""
    model, preprocessor = load_model_and_preprocessor()
    reference_date = df["Date"].max() + pd.Timedelta(days=7)
    features = _compute_inference_features(df, home_team, away_team, reference_date)
    X = pd.DataFrame([features])[FEATURE_COLS]
    X_transformed = preprocessor.transform(X)
    proba = model.predict_proba(X_transformed)[0]
    classes = list(model.classes_)
    return (
        float(proba[classes.index("H")]),
        float(proba[classes.index("D")]),
        float(proba[classes.index("A")]),
    )


# ---------------------------------------------------------------------------
# UI helpers — shared
# ---------------------------------------------------------------------------

def _form_badge(result: str) -> str:
    """Return a coloured badge for a single W/D/L result."""
    cfg = {
        "W": ("#198754", "W"),
        "D": ("#fd7e14", "D"),
        "L": ("#dc3545", "L"),
    }
    colour, text = cfg.get(result, ("#6c757d", "?"))
    return (
        f"<span style='display:inline-block; width:28px; height:28px; "
        f"border-radius:50%; background:{colour}; color:white; "
        f"text-align:center; line-height:28px; font-weight:700; "
        f"font-size:0.75rem; margin:2px;'>{text}</span>"
    )


def _form_strip(results: list[str]) -> str:
    """Render a row of form badges."""
    if not results:
        return "<span style='color:#6c757d;'>No data</span>"
    return "".join(_form_badge(r) for r in results)


def _metric_card(title: str, value: str, delta: str = "", colour: str = "#3b82d4") -> str:
    """Render a small metric card."""
    delta_html = (
        f"<div style='font-size:0.75rem; color:#6c757d; margin-top:2px;'>{delta}</div>"
        if delta else ""
    )
    return (
        f"<div style='background:#f7f8fa; border:1px solid #e5e7eb; border-radius:8px; "
        f"padding:12px 16px; text-align:center;'>"
        f"<div style='font-size:0.75rem; color:#57606a; margin-bottom:4px;'>{title}</div>"
        f"<div style='font-size:1.5rem; font-weight:700; color:{colour};'>{value}</div>"
        f"{delta_html}"
        f"</div>"
    )


def _h_bar(value: float, max_val: float, colour: str) -> str:
    """Inline horizontal mini-bar for comparison tables."""
    pct = (value / max_val * 100) if max_val > 0 else 0
    return (
        f"<div style='display:flex; align-items:center; gap:8px;'>"
        f"<div style='flex:1; background:#e9ecef; border-radius:4px; height:10px;'>"
        f"<div style='background:{colour}; width:{pct:.1f}%; height:10px; border-radius:4px;'></div>"
        f"</div>"
        f"<span style='font-size:0.85rem; min-width:36px;'>{value:.2f}</span>"
        f"</div>"
    )


# ---------------------------------------------------------------------------
# Tab 1 — Football Fans
# ---------------------------------------------------------------------------

def _render_fans_tab(
    home_team: str,
    away_team: str,
    prob_h: float,
    prob_d: float,
    prob_a: float,
    predicted: str,
    features: dict,
) -> None:
    """Render the form and quick-stats view (the headline prediction is shown above the tabs)."""

    # ---- Last 5 form strip
    st.markdown("#### Recent Form (Last 5 Matches)")
    fc1, fc2 = st.columns(2)
    with fc1:
        st.markdown(f"**🏠 {home_team}**")
        st.markdown(
            _form_strip(features.get("home_last5", [])),
            unsafe_allow_html=True,
        )
        hf = features.get("home_form", np.nan)
        st.caption(f"{hf:.0f} pts from last 5" if not np.isnan(hf) else "No form data")
    with fc2:
        st.markdown(f"**✈️ {away_team}**")
        st.markdown(
            _form_strip(features.get("away_last5", [])),
            unsafe_allow_html=True,
        )
        af = features.get("away_form", np.nan)
        st.caption(f"{af:.0f} pts from last 5" if not np.isnan(af) else "No form data")

    st.divider()

    # ---- Quick comparison cards
    st.markdown("#### Quick Stats Comparison")
    mc1, mc2, mc3, mc4 = st.columns(4)

    hf_val = features.get("home_form", np.nan)
    af_val = features.get("away_form", np.nan)
    hhr = features.get("home_home_record", np.nan)
    aar = features.get("away_away_record", np.nan)
    hgs = features.get("home_goals_scored_avg", np.nan)
    ags = features.get("away_goals_scored_avg", np.nan)
    h2h_hw = features.get("h2h_home_wins", np.nan)

    with mc1:
        st.markdown(
            _metric_card(
                "Home Form",
                f"{hf_val:.0f} pts" if not np.isnan(hf_val) else "N/A",
                f"Away: {af_val:.0f} pts" if not np.isnan(af_val) else "",
                "#1a7f4b",
            ),
            unsafe_allow_html=True,
        )
    with mc2:
        st.markdown(
            _metric_card(
                "Home Win Rate",
                f"{hhr:.0%}" if not np.isnan(hhr) else "N/A",
                "at home this season",
                "#1565c0",
            ),
            unsafe_allow_html=True,
        )
    with mc3:
        st.markdown(
            _metric_card(
                "Away Win Rate",
                f"{aar:.0%}" if not np.isnan(aar) else "N/A",
                "on road this season",
                "#7c5cd8",
            ),
            unsafe_allow_html=True,
        )
    with mc4:
        st.markdown(
            _metric_card(
                "H2H Home Wins",
                f"{h2h_hw:.0%}" if not np.isnan(h2h_hw) else "N/A",
                "in recent meetings",
                "#fd7e14",
            ),
            unsafe_allow_html=True,
        )

    st.caption(
        "⚠️ Based on historical match data only. No betting odds or real-time data are used."
    )


# ---------------------------------------------------------------------------
# Tab 2 — Analysts & Journalists
# ---------------------------------------------------------------------------

def _render_analysts_tab(
    home_team: str,
    away_team: str,
    prob_h: float,
    prob_d: float,
    prob_a: float,
    features: dict,
) -> None:
    """Render the Sports Analysts & Journalists view."""

    # ---- Side-by-side stat comparison table
    st.markdown("#### 📋 Pre-Match Statistics Comparison")

    def _fmt(v, fmt=".2f", suffix=""):
        return f"{v:{fmt}}{suffix}" if not (isinstance(v, float) and np.isnan(v)) else "N/A"

    rows = [
        ("Form (last 5 pts)", features["home_form"], features["away_form"], 15.0),
        ("Goals scored avg (last 5)", features["home_goals_scored_avg"], features["away_goals_scored_avg"], 4.0),
        ("Goals conceded avg (last 5)", features["home_goals_conceded_avg"], features["away_goals_conceded_avg"], 4.0),
        ("Home/Away win rate (season)", features["home_home_record"], features["away_away_record"], 1.0),
        ("Rest days since last match", features["home_rest_days"], features["away_rest_days"], 20.0),
    ]

    table_html = (
        "<table style='width:100%; border-collapse:collapse; font-size:0.9rem;'>"
        "<thead><tr>"
        f"<th style='text-align:left; padding:8px; border-bottom:2px solid #e5e7eb;'>Metric</th>"
        f"<th style='text-align:center; padding:8px; border-bottom:2px solid #e5e7eb;'>🏠 {home_team}</th>"
        f"<th style='text-align:center; padding:8px; border-bottom:2px solid #e5e7eb;'>✈️ {away_team}</th>"
        "</tr></thead><tbody>"
    )
    for metric, hval, aval, mx in rows:
        h_safe = hval if not (isinstance(hval, float) and np.isnan(hval)) else 0.0
        a_safe = aval if not (isinstance(aval, float) and np.isnan(aval)) else 0.0
        table_html += (
            f"<tr style='border-bottom:1px solid #f0f0f0;'>"
            f"<td style='padding:8px; color:#57606a;'>{metric}</td>"
            f"<td style='padding:8px;'>{_h_bar(h_safe, mx, '#1a7f4b')}</td>"
            f"<td style='padding:8px;'>{_h_bar(a_safe, mx, '#1565c0')}</td>"
            f"</tr>"
        )
    table_html += "</tbody></table>"
    st.markdown(table_html, unsafe_allow_html=True)

    st.divider()

    # ---- Probability breakdown with context
    st.markdown("#### 📊 Probability Breakdown")
    pa_col1, pa_col2 = st.columns([2, 1])
    with pa_col1:
        probs_df = pd.DataFrame({
            "Outcome": [f"🏠 {home_team} Win", "Draw", f"✈️ {away_team} Win"],
            "Probability": [prob_h, prob_d, prob_a],
            "Percentage": [f"{prob_h:.1%}", f"{prob_d:.1%}", f"{prob_a:.1%}"],
        })
        st.dataframe(
            probs_df[["Outcome", "Percentage"]].set_index("Outcome"),
            width="stretch",
        )
    with pa_col2:
        margin = max(prob_h, prob_d, prob_a) - sorted([prob_h, prob_d, prob_a])[-2]
        st.markdown(
            _metric_card("Margin", f"{margin:.1%}", "over 2nd outcome", "#3b82d4"),
            unsafe_allow_html=True,
        )
        fd = features.get("form_diff", np.nan)
        st.markdown(
            _metric_card(
                "Form Diff",
                f"{fd:+.0f}" if not np.isnan(fd) else "N/A",
                "home − away pts",
                "#7c5cd8" if not np.isnan(fd) and fd >= 0 else "#dc3545",
            ),
            unsafe_allow_html=True,
        )

    st.divider()

    # ---- Goal scoring trends (last 5 as a simple table)
    st.markdown("#### ⚽ Goal Scoring Trend (Last 5 Matches)")
    gt1, gt2 = st.columns(2)

    def _trend_table(team: str, trend: list[tuple[int, int]]) -> None:
        if not trend:
            st.caption("No data available.")
            return
        rows_t = [
            {"Match": f"M{i+1}", "Scored": s, "Conceded": c}
            for i, (s, c) in enumerate(trend)
        ]
        t_df = pd.DataFrame(rows_t).set_index("Match")
        st.dataframe(t_df, width="stretch")
        avg_scored = np.mean([s for s, _ in trend])
        avg_conc = np.mean([c for _, c in trend])
        st.caption(f"Avg scored: **{avg_scored:.2f}** | Avg conceded: **{avg_conc:.2f}**")

    with gt1:
        st.markdown(f"**🏠 {home_team}**")
        _trend_table(home_team, features.get("home_goal_trend", []))

    with gt2:
        st.markdown(f"**✈️ {away_team}**")
        _trend_table(away_team, features.get("away_goal_trend", []))

    st.divider()

    # ---- Feature importance
    fi_path = MODELS_DIR / "feature_importance.png"
    if fi_path.exists():
        st.markdown("#### 🔍 Model Feature Importance")
        st.image(str(fi_path), caption="Feature importance from the trained Random Forest model.")
    else:
        st.info("Feature importance chart not found. Run `src/interpret_model.py` to generate it.")

    st.caption(
        "Model: Random Forest with GridSearchCV tuning. "
        "Features are strictly pre-match (no betting odds, no post-match data)."
    )


# ---------------------------------------------------------------------------
# Tab 3 — Coaches
# ---------------------------------------------------------------------------

def _render_coaches_tab(
    home_team: str,
    away_team: str,
    prob_h: float,
    prob_d: float,
    prob_a: float,
    predicted: str,
    features: dict,
) -> None:
    """Render the Coaches tactical scouting view."""

    st.markdown("#### 🧑‍🏫 Tactical Scouting Panel")

    # ---- Rest advantage callout
    hr = features.get("home_rest_days", np.nan)
    ar = features.get("away_rest_days", np.nan)
    rd = features.get("rest_diff", np.nan)

    if not np.isnan(rd):
        if abs(rd) <= 1:
            rest_msg = "⚖️ Both teams are equally rested."
            rest_col = "#198754"
        elif rd > 0:
            rest_msg = f"💤 **{home_team}** has {rd:.0f} more rest days — fresher side."
            rest_col = "#1a7f4b"
        else:
            rest_msg = f"💤 **{away_team}** has {abs(rd):.0f} more rest days — fresher side."
            rest_col = "#1565c0"
        st.markdown(
            f"<div style='padding:12px 16px; background:#f0fff4; border-left:4px solid {rest_col}; "
            f"border-radius:4px; margin-bottom:16px;'>{rest_msg}</div>",
            unsafe_allow_html=True,
        )

    # ---- Side-by-side scouting metrics
    sc1, sc2 = st.columns(2)

    def _scout_section(team_name: str, is_home: bool) -> None:
        icon = "🏠" if is_home else "✈️"
        colour = "#1a7f4b" if is_home else "#1565c0"
        venue_label = "Home" if is_home else "Away"

        form = features.get("home_form" if is_home else "away_form", np.nan)
        last5 = features.get("home_last5" if is_home else "away_last5", [])
        win_rate = features.get(
            "home_home_record" if is_home else "away_away_record", np.nan
        )
        gsc = features.get(
            "home_goals_scored_avg" if is_home else "away_goals_scored_avg", np.nan
        )
        gcc = features.get(
            "home_goals_conceded_avg" if is_home else "away_goals_conceded_avg", np.nan
        )
        rest = features.get("home_rest_days" if is_home else "away_rest_days", np.nan)

        st.markdown(f"**{icon} {team_name}** ({venue_label})")

        # Form strip
        st.markdown("*Form (last 5):*")
        st.markdown(_form_strip(last5), unsafe_allow_html=True)

        st.markdown("")

        # Key numbers as mini-metrics
        m1, m2 = st.columns(2)
        with m1:
            st.markdown(
                _metric_card("Form pts", f"{form:.0f}" if not np.isnan(form) else "N/A", "last 5", colour),
                unsafe_allow_html=True,
            )
        with m2:
            st.markdown(
                _metric_card(f"{venue_label} Win Rate", f"{win_rate:.0%}" if not np.isnan(win_rate) else "N/A", "this season", colour),
                unsafe_allow_html=True,
            )

        st.markdown("")
        m3, m4 = st.columns(2)
        with m3:
            st.markdown(
                _metric_card("Goals scored avg", f"{gsc:.2f}" if not np.isnan(gsc) else "N/A", "last 5 games", colour),
                unsafe_allow_html=True,
            )
        with m4:
            st.markdown(
                _metric_card("Goals conceded avg", f"{gcc:.2f}" if not np.isnan(gcc) else "N/A", "last 5 games", "#dc3545" if not np.isnan(gcc) and gcc > 1.5 else "#198754"),
                unsafe_allow_html=True,
            )

        rest_str = f"{rest:.0f} days" if not np.isnan(rest) else "N/A"
        st.markdown(f"*Rest days:* **{rest_str}**")

    with sc1:
        with st.container(border=True):
            _scout_section(home_team, is_home=True)
    with sc2:
        with st.container(border=True):
            _scout_section(away_team, is_home=False)

    st.divider()

    # ---- Head-to-head history panel
    st.markdown("#### ⚔️ Head-to-Head History")
    h2h_records = features.get("h2h_records", [])

    if not h2h_records:
        st.info("No head-to-head history found between these two teams.")
    else:
        h2h_home_wins = features.get("h2h_home_wins", np.nan)
        h2h_draws = features.get("h2h_draws", np.nan)
        total = len(h2h_records)
        away_wins_frac = 1.0 - (h2h_home_wins or 0) - (h2h_draws or 0)

        hh1, hh2, hh3 = st.columns(3)
        with hh1:
            st.markdown(
                _metric_card(f"{home_team} Wins", f"{h2h_home_wins:.0%}" if not np.isnan(h2h_home_wins) else "N/A", f"{round(h2h_home_wins * total) if not np.isnan(h2h_home_wins) else '?'} of {total}", "#1a7f4b"),
                unsafe_allow_html=True,
            )
        with hh2:
            st.markdown(
                _metric_card("Draws", f"{h2h_draws:.0%}" if not np.isnan(h2h_draws) else "N/A", f"{round(h2h_draws * total) if not np.isnan(h2h_draws) else '?'} of {total}", "#6c757d"),
                unsafe_allow_html=True,
            )
        with hh3:
            st.markdown(
                _metric_card(f"{away_team} Wins", f"{away_wins_frac:.0%}", f"{round(away_wins_frac * total)} of {total}", "#1565c0"),
                unsafe_allow_html=True,
            )

        st.markdown("")
        st.markdown("**Recent meetings:**")
        h2h_df_rows = []
        for rec in reversed(h2h_records):
            winner = (
                rec["home"] if rec["result"] == "H"
                else rec["away"] if rec["result"] == "A"
                else "Draw"
            )
            h2h_df_rows.append({
                "Date": rec["date"],
                "Home": rec["home"],
                "Score": rec["score"],
                "Away": rec["away"],
                "Winner": winner,
            })
        h2h_df = pd.DataFrame(h2h_df_rows)
        st.dataframe(h2h_df.set_index("Date"), width="stretch")

    st.divider()

    # ---- Model verdict summary for coaching context
    st.markdown("#### 📌 Model Verdict")
    verdict_map = {
        "H": f"The model favours **{home_team}** to win at home.",
        "D": "The model predicts this match is likely to end in a **Draw**.",
        "A": f"The model favours **{away_team}** to win away from home.",
    }
    conf = max(prob_h, prob_d, prob_a)
    st.info(
        f"{verdict_map[predicted]} "
        f"Confidence: **{conf:.1%}**. "
        f"Use this alongside your own tactical analysis — the model uses only statistical signals."
    )

    st.caption(
        "Features used: recent form, home/away win rate, goals scored/conceded avg, "
        "rest days, and head-to-head history. No betting odds or real-time data."
    )


# ---------------------------------------------------------------------------
# Match overview — header, outcome bar, scoreline, reasons
# ---------------------------------------------------------------------------

# Club colours (primary) and short codes used in the match header and pitch
TEAM_STYLE: dict[str, tuple[str, str]] = {
    "Arsenal": ("ARS", "#db0007"),
    "Aston Villa": ("AVL", "#670e36"),
    "Bournemouth": ("BOU", "#b50e12"),
    "Brentford": ("BRE", "#c8102e"),
    "Brighton": ("BHA", "#0057b8"),
    "Burnley": ("BUR", "#6c1d45"),
    "Chelsea": ("CHE", "#034694"),
    "Crystal Palace": ("CRY", "#1b458f"),
    "Everton": ("EVE", "#003399"),
    "Fulham": ("FUL", "#2b2b2b"),
    "Leeds United": ("LEE", "#1d428a"),
    "Leicester City": ("LEI", "#003090"),
    "Liverpool": ("LIV", "#c8102e"),
    "Manchester City": ("MCI", "#6cabdd"),
    "Manchester United": ("MUN", "#da291c"),
    "Newcastle United": ("NEW", "#241f20"),
    "Nottingham Forest": ("NFO", "#dd0000"),
    "Southampton": ("SOU", "#d71920"),
    "Tottenham": ("TOT", "#132257"),
    "West Ham": ("WHU", "#7a263a"),
}

# How much each unavailable starter weakens a team. This is a simple rule of
# thumb applied on top of the trained model, which has no player data.
ABSENCE_WIN_FACTOR = 0.92      # own win probability × 0.92 per missing player
ABSENCE_OPP_FACTOR = 1.06      # opponent win probability × 1.06 per missing player
ABSENCE_GOALS_FACTOR = 0.94    # own expected goals × 0.94 per missing player


def _team_style(team: str) -> tuple[str, str]:
    return TEAM_STYLE.get(team, (team[:3].upper(), "#57606a"))


@st.cache_data(show_spinner=False)
def load_metrics() -> dict:
    """Hold-out accuracy saved by src/train_model.py (empty if not trained yet)."""
    path = MODELS_DIR / "metrics.json"
    if not path.exists():
        return {}
    import json
    return json.loads(path.read_text())


@st.cache_data(show_spinner="Running prediction...")
def get_prediction(home_team: str, away_team: str) -> tuple[tuple[float, float, float], dict]:
    """Model probabilities and pre-match features for a fixture (cached per pair)."""
    df = load_match_data()
    probs = predict(home_team, away_team, df)
    reference_date = df["Date"].max() + pd.Timedelta(days=7)
    features = _compute_inference_features(df, home_team, away_team, reference_date)
    return probs, features


@st.cache_data(show_spinner=False)
def expected_goals(home_team: str, away_team: str) -> tuple[float, float]:
    """Expected goals for each side from attack/defence strength over the last 38 games."""
    df = load_match_data()
    recent = df[df["Season"] == df["Season"].max()]
    league_home = recent["FTHG"].mean()
    league_away = recent["FTAG"].mean()
    league_avg = (league_home + league_away) / 2

    def _strength(team: str) -> tuple[float, float]:
        games = df[(df["HomeTeam"] == team) | (df["AwayTeam"] == team)].tail(38)
        scored = np.where(games["HomeTeam"] == team, games["FTHG"], games["FTAG"]).mean()
        conceded = np.where(games["HomeTeam"] == team, games["FTAG"], games["FTHG"]).mean()
        return scored / league_avg, conceded / league_avg

    h_att, h_def = _strength(home_team)
    a_att, a_def = _strength(away_team)
    return float(h_att * a_def * league_home), float(a_att * h_def * league_away)


def _poisson(k: int, lam: float) -> float:
    return float(np.exp(-lam) * lam ** k / np.prod(range(1, k + 1)))


def scoreline_odds(lam_home: float, lam_away: float) -> tuple[tuple[int, int], float, float]:
    """Most likely scoreline, its probability, and the chance of 3+ goals."""
    best, best_p, under = (0, 0), 0.0, 0.0
    for h in range(8):
        for a in range(8):
            p = _poisson(h, lam_home) * _poisson(a, lam_away)
            if p > best_p:
                best, best_p = (h, a), p
            if h + a <= 2:
                under += p
    return best, best_p, 1 - under


def adjust_for_absences(
    probs: tuple[float, float, float], home_out: int, away_out: int
) -> tuple[float, float, float]:
    """Shift the model's probabilities for unavailable players."""
    h, d, a = probs
    h *= ABSENCE_WIN_FACTOR ** home_out * ABSENCE_OPP_FACTOR ** away_out
    a *= ABSENCE_WIN_FACTOR ** away_out * ABSENCE_OPP_FACTOR ** home_out
    total = h + d + a
    return h / total, d / total, a / total


def prediction_reasons(features: dict, home_team: str, away_team: str) -> list[str]:
    """Plain-language reasons behind the prediction, strongest first."""
    reasons: list[tuple[float, str]] = []

    elo = features.get("elo_diff", np.nan)
    if not np.isnan(elo):
        stronger = home_team if elo >= 0 else away_team
        reasons.append((abs(elo) / 40, f"📈 **{stronger}** rate higher overall "
                        f"(Elo gap of {abs(elo):.0f} points, including home advantage)"))

    hf, af = features.get("home_form", np.nan), features.get("away_form", np.nan)
    if not (np.isnan(hf) or np.isnan(af)) and hf != af:
        better = home_team if hf > af else away_team
        reasons.append((abs(hf - af) / 3, f"🔥 **{better}** in better form: "
                        f"{max(hf, af):.0f} pts from the last 5 vs {min(hf, af):.0f}"))

    hppg, appg = features.get("home_ppg_long", np.nan), features.get("away_ppg_long", np.nan)
    if not (np.isnan(hppg) or np.isnan(appg)) and abs(hppg - appg) >= 0.15:
        better = home_team if hppg > appg else away_team
        reasons.append((abs(hppg - appg) * 4, f"📅 **{better}** have earned more over the last 38 games "
                        f"({max(hppg, appg):.2f} vs {min(hppg, appg):.2f} points per game)"))

    records = features.get("h2h_records", [])
    if len(records) >= 3:
        hw = features.get("h2h_home_wins", 0) or 0
        aw = 1 - hw - (features.get("h2h_draws", 0) or 0)
        n = len(records)
        if abs(hw - aw) >= 0.2:
            leader, wins = (home_team, hw) if hw > aw else (away_team, aw)
            reasons.append((abs(hw - aw) * 3, f"⚔️ **{leader}** won {round(wins * n)} of the last {n} meetings"))

    reasons.sort(key=lambda r: r[0], reverse=True)
    return [text for _, text in reasons[:3]]


def _render_match_header(home_team: str, away_team: str, features: dict) -> None:
    def _side(team: str, venue: str, last5: list[str]) -> str:
        code, colour = _team_style(team)
        return (
            f"<div style='text-align:center; flex:1;'>"
            f"<div style='width:56px; height:56px; border-radius:50%; background:{colour}; color:#fff; "
            f"margin:0 auto 8px; display:flex; align-items:center; justify-content:center; "
            f"font-weight:700; letter-spacing:0.5px;'>{code}</div>"
            f"<div style='font-size:1.15rem; font-weight:700;'>{team}</div>"
            f"<div style='font-size:0.8rem; color:#57606a; margin:2px 0 6px;'>{venue}</div>"
            f"<div>{_form_strip(last5)}</div>"
            f"</div>"
        )

    st.markdown(
        "<div style='display:flex; align-items:center; gap:12px; padding:18px 12px; "
        "border:1px solid #e5e7eb; border-radius:12px; background:#ffffff; margin-bottom:16px;'>"
        + _side(home_team, "Home", features.get("home_last5", []))
        + "<div style='font-size:0.9rem; color:#8c959f; font-weight:600;'>VS</div>"
        + _side(away_team, "Away", features.get("away_last5", []))
        + "</div>",
        unsafe_allow_html=True,
    )


def _render_outcome_bar(home_team: str, away_team: str, probs: tuple[float, float, float]) -> None:
    prob_h, prob_d, prob_a = probs
    outcomes = [
        (f"{home_team} win", prob_h, _team_style(home_team)[1]),
        ("Draw", prob_d, "#8c959f"),
        (f"{away_team} win", prob_a, _team_style(away_team)[1]),
    ]
    label, conf, _ = max(outcomes, key=lambda o: o[1])
    if conf >= 0.55:
        conf_text, conf_colour = "High confidence", "#198754"
    elif conf >= 0.40:
        conf_text, conf_colour = "Moderate confidence", "#bf6a02"
    else:
        conf_text, conf_colour = "Too close to call", "#cf222e"

    segments = "".join(
        f"<div style='width:{p * 100:.1f}%; background:{c}; color:#fff; height:38px; "
        f"display:flex; align-items:center; justify-content:center; font-size:0.85rem; "
        f"font-weight:600; white-space:nowrap; overflow:hidden;'>{p:.0%}</div>"
        for _, p, c in outcomes
    )
    legend = "".join(
        f"<span style='margin-right:16px; font-size:0.82rem; color:#57606a;'>"
        f"<span style='display:inline-block; width:10px; height:10px; border-radius:2px; "
        f"background:{c}; margin-right:5px;'></span>{name}</span>"
        for name, _, c in outcomes
    )
    st.markdown(
        f"<div style='display:flex; justify-content:space-between; align-items:baseline; "
        f"flex-wrap:wrap; gap:4px; margin-bottom:8px;'>"
        f"<span style='font-size:1.5rem; font-weight:800;'>{label}</span>"
        f"<span style='color:{conf_colour}; font-weight:600;'>{conf:.0%} · {conf_text}</span></div>"
        f"<div style='display:flex; border-radius:8px; overflow:hidden;'>{segments}</div>"
        f"<div style='margin-top:8px;'>{legend}</div>",
        unsafe_allow_html=True,
    )


def _render_key_numbers(home_team: str, away_team: str, home_out: int, away_out: int) -> None:
    lam_h, lam_a = expected_goals(home_team, away_team)
    lam_h *= ABSENCE_GOALS_FACTOR ** home_out
    lam_a *= ABSENCE_GOALS_FACTOR ** away_out
    (sh, sa), score_p, over = scoreline_odds(lam_h, lam_a)
    metrics = load_metrics()

    c1, c2, c3 = st.columns(3)
    with c1, st.container(border=True):
        st.metric("Most likely score", f"{sh}–{sa}")
        st.caption(f"{score_p:.0%} chance · expected goals {lam_h:.1f}–{lam_a:.1f}")
    with c2, st.container(border=True):
        st.metric("Over 2.5 goals", f"{over:.0%}")
        st.caption("Chance of 3 or more goals in the match")
    with c3, st.container(border=True):
        if metrics:
            acc, base = metrics["holdout_accuracy"], metrics["home_pick_baseline"]
            gap = round((acc - base) * 100)
            st.metric("Model accuracy", f"{acc:.0%}",
                      f"{gap:+d} pts vs home-pick" if gap else None)
            st.caption(f"On {metrics['holdout_matches']} unseen matches · always picking "
                       f"home wins scores {base:.0%}")
        else:
            st.metric("Model accuracy", "—")
            st.caption("Run src/train_model.py to measure it")


def _render_overview(home_team: str, away_team: str) -> tuple[tuple[float, float, float], dict]:
    """Top-of-page summary. Returns the (absence-adjusted) probabilities and features."""
    model_probs, features = get_prediction(home_team, away_team)
    home_out = len(_unavailable_players(home_team))
    away_out = len(_unavailable_players(away_team))
    probs = adjust_for_absences(model_probs, home_out, away_out)

    _render_match_header(home_team, away_team, features)
    with st.container(border=True):
        _render_outcome_bar(home_team, away_team, probs)
        if home_out or away_out:
            st.caption(
                f"Adjusted for unavailable players ({home_team}: {home_out}, {away_team}: {away_out}). "
                "Change them in the Squad tab."
            )
    _render_key_numbers(home_team, away_team, home_out, away_out)

    reasons = prediction_reasons(features, home_team, away_team)
    if reasons:
        with st.container(border=True):
            st.markdown("**Why this prediction**")
            for reason in reasons:
                st.markdown(reason)
    return probs, features


# ---------------------------------------------------------------------------
# Tab 4 — Squad & Player Availability
# ---------------------------------------------------------------------------

# Pitch positions for a 4-3-3, in squad order (GK, 4 DEF, 3 MID, 3 FWD)
_PITCH_SPOTS = [
    (40, 130),
    (120, 40), (120, 100), (120, 160), (120, 220),
    (230, 65), (230, 130), (230, 195),
    (340, 50), (365, 130), (340, 210),
]


def _squad(team: str) -> list[dict]:
    return _get_squad_data(team, seed=sum(ord(c) for c in team))


def _unavailable_players(team: str) -> list[str]:
    """Players marked out for the next match (starts from the simulated injury list)."""
    key = f"out_{team}"
    if key not in st.session_state:
        st.session_state[key] = [
            p["name"] for p in _squad(team)
            if p["status"] in (_STATUS_INJURED, _STATUS_SUSPENDED)
        ]
    return st.session_state[key]


def _pitch_svg(team: str, players: list[dict], out: list[str]) -> str:
    _, colour = _team_style(team)
    lines = "#8fc79a"
    dots = ""
    for (x, y), p in zip(_PITCH_SPOTS, players):
        is_out = p["name"] in out
        fill = "#8c959f" if is_out else colour   # grey = unavailable (some kits are red)
        surname = p["name"].split()[-1]
        dash = " stroke-dasharray='4 3'" if is_out else ""
        mark = " ✕" if is_out else ""
        dots += (
            f"<circle cx='{x}' cy='{y}' r='15' fill='{fill}' stroke='#ffffff' stroke-width='2'{dash}/>"
            f"<text x='{x}' y='{y + 4}' text-anchor='middle' font-size='11' font-weight='700' "
            f"fill='#ffffff'>{p['no']}</text>"
            f"<text x='{x}' y='{y + 29}' text-anchor='middle' font-size='10.5' fill='#0d3b17' "
            f"font-weight='600'>{surname}{mark}</text>"
        )
    return (
        f"<svg viewBox='0 0 440 262' width='100%' role='img' aria-label='{team} line-up on a pitch'>"
        f"<rect x='1' y='1' width='438' height='260' rx='8' fill='#d9f0dc' stroke='{lines}'/>"
        f"<line x1='290' y1='1' x2='290' y2='261' stroke='{lines}'/>"
        f"<circle cx='290' cy='131' r='32' fill='none' stroke='{lines}'/>"
        f"<rect x='1' y='76' width='60' height='110' fill='none' stroke='{lines}'/>"
        f"<rect x='1' y='106' width='22' height='50' fill='none' stroke='{lines}'/>"
        f"{dots}</svg>"
    )


def _render_squad_tab(home_team: str, away_team: str) -> None:
    """Render line-ups on a pitch, with controls to mark players unavailable."""
    st.caption(
        "Mark players as unavailable and the prediction at the top updates. "
        "Ratings and the starting injury list are simulated for demonstration."
    )
    pos_order = {"GK": 0, "DEF": 1, "MID": 2, "FWD": 3}

    for col, team, venue in zip(st.columns(2), (home_team, away_team), ("🏠 Home", "✈️ Away")):
        with col, st.container(border=True):
            players = sorted(_squad(team), key=lambda p: pos_order[p["pos"]])
            _unavailable_players(team)  # make sure the default list exists
            out = st.multiselect(
                f"{venue} · {team} — unavailable",
                [p["name"] for p in players],
                key=f"out_{team}",
                placeholder="Everyone available",
            )
            st.markdown(_pitch_svg(team, players, out), unsafe_allow_html=True)

            table = pd.DataFrame([
                {
                    "#": p["no"],
                    "Player": p["name"],
                    "Pos": p["pos"],
                    "Rating": p["rating"],
                    "G": p["goals"],
                    "A": p["assists"],
                    "Status": (
                        "❌ Out" if p["name"] in out
                        else _STATUS_DOUBTFUL if p["status"] == _STATUS_DOUBTFUL
                        else _STATUS_FIT
                    ),
                }
                for p in players
            ])
            st.dataframe(
                table,
                hide_index=True,
                width="stretch",
                column_config={
                    "Rating": st.column_config.ProgressColumn(
                        "Rating", min_value=4.0, max_value=10.0, format="%.1f"
                    ),
                },
            )


# ---------------------------------------------------------------------------
# Page layout
# ---------------------------------------------------------------------------

def _swap_teams() -> None:
    st.session_state["home"], st.session_state["away"] = (
        st.session_state["away"], st.session_state["home"]
    )


def main() -> None:
    st.set_page_config(
        page_title="Premier League Predictor",
        page_icon="⚽",
        layout="wide",
    )

    df = load_match_data()
    all_teams = sorted(df["HomeTeam"].unique().tolist())
    st.session_state.setdefault("home", "Manchester City" if "Manchester City" in all_teams else all_teams[0])
    st.session_state.setdefault("away", "Arsenal" if "Arsenal" in all_teams else all_teams[1])

    # ------------------------------------------------------------- Sidebar
    with st.sidebar:
        st.markdown("## ⚽ Match setup")
        home_team = st.selectbox("🏠 Home team", all_teams, key="home")
        st.button("⇅ Swap teams", on_click=_swap_teams, width="stretch")
        away_team = st.selectbox("✈️ Away team", all_teams, key="away")

        same_team = home_team == away_team
        if same_team:
            st.warning("Pick two different teams.")
        if st.button("Predict outcome", type="primary", disabled=same_team, width="stretch"):
            st.session_state["predicted_pair"] = (home_team, away_team)

        st.divider()
        st.caption(
            "Trained Random Forest using pre-match data only: Elo rating, form, "
            "home/away record, head-to-head and goal averages. No betting odds."
        )
        st.caption("⚠️ The match data in this demo is simulated, not real results.")

    # ------------------------------------------------------------ Main area
    st.title("Premier League Match Predictor")

    if st.session_state.get("predicted_pair") != (home_team, away_team) or same_team:
        if "predicted_pair" in st.session_state and not same_team:
            st.info("👈 Teams changed. Click **Predict outcome** in the sidebar to update.")
        else:
            st.info("👈 Pick the home and away teams in the sidebar (tap **»** on a phone), "
                    "then click **Predict outcome**.")
        return

    probs, features = _render_overview(home_team, away_team)
    prob_h, prob_d, prob_a = probs
    predicted = max({"H": prob_h, "D": prob_d, "A": prob_a}.items(), key=lambda kv: kv[1])[0]

    st.markdown("")
    tab_form, tab_analysts, tab_coaches, tab_squad = st.tabs([
        "📈 Form & stats",
        "📊 Analysts",
        "🧑‍🏫 Coaches",
        "👥 Squad",
    ])
    with tab_form:
        _render_fans_tab(home_team, away_team, prob_h, prob_d, prob_a, predicted, features)
    with tab_analysts:
        _render_analysts_tab(home_team, away_team, prob_h, prob_d, prob_a, features)
    with tab_coaches:
        _render_coaches_tab(home_team, away_team, prob_h, prob_d, prob_a, predicted, features)
    with tab_squad:
        _render_squad_tab(home_team, away_team)


if __name__ == "__main__":
    main()
