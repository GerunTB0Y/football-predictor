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

def _prob_bar(label: str, prob: float, is_predicted: bool, colour: str) -> str:
    """Render a labelled probability progress bar."""
    weight = "700" if is_predicted else "400"
    trophy = "🏆 " if is_predicted else ""
    bg = colour if is_predicted else "#adb5bd"
    return (
        f"<div style='margin-bottom:12px;'>"
        f"<span style='font-weight:{weight}; font-size:0.95rem;'>{trophy}{label}</span>"
        f"<div style='background:#e9ecef; border-radius:6px; height:16px; margin:4px 0;'>"
        f"<div style='background:{bg}; width:{prob*100:.1f}%; height:16px; "
        f"border-radius:6px; transition:width 0.4s;'></div>"
        f"</div>"
        f"<span style='font-size:1.4rem; font-weight:{weight}; color:{bg};'>"
        f"{prob:.1%}</span>"
        f"</div>"
    )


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
    """Render the Football Fans view."""

    # ---- Confidence meter (big headline)
    winner_label = {
        "H": f"🏠 {home_team} wins",
        "D": "🤝 Draw",
        "A": f"✈️ {away_team} wins",
    }[predicted]
    conf = max(prob_h, prob_d, prob_a)

    if conf >= 0.55:
        conf_text, conf_colour = "High confidence", "#198754"
    elif conf >= 0.40:
        conf_text, conf_colour = "Moderate confidence", "#fd7e14"
    else:
        conf_text, conf_colour = "Too close to call", "#dc3545"

    st.markdown(
        f"<div style='text-align:center; padding:20px; background:#f7f8fa; "
        f"border-radius:12px; border:1px solid #e5e7eb; margin-bottom:20px;'>"
        f"<div style='font-size:2rem; font-weight:800;'>{winner_label}</div>"
        f"<div style='font-size:1.1rem; color:{conf_colour}; font-weight:600; margin-top:6px;'>"
        f"{conf:.1%} — {conf_text}"
        f"</div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    # ---- Probability bars
    st.markdown("#### Match Outcome Probabilities")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            _prob_bar(f"🏠 {home_team}", prob_h, predicted == "H", "#1a7f4b"),
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            _prob_bar("Draw", prob_d, predicted == "D", "#6c757d"),
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            _prob_bar(f"✈️ {away_team}", prob_a, predicted == "A", "#1565c0"),
            unsafe_allow_html=True,
        )

    st.divider()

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
            use_container_width=True,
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
        st.dataframe(t_df, use_container_width=True)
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

        st.markdown(
            f"<div style='border:1px solid #e5e7eb; border-radius:10px; padding:16px; "
            f"border-top:4px solid {colour};'>",
            unsafe_allow_html=True,
        )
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

        st.markdown("</div>", unsafe_allow_html=True)

    with sc1:
        _scout_section(home_team, is_home=True)
    with sc2:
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
        st.dataframe(h2h_df.set_index("Date"), use_container_width=True)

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
# Tab 4 — Squad & Player Availability
# ---------------------------------------------------------------------------

def _render_squad_tab(home_team: str, away_team: str) -> None:
    """Render the Squad & Player Availability view for both teams."""

    sq1, sq2 = st.columns(2)

    def _render_team_squad(team: str, is_home: bool) -> None:
        icon = "🏠" if is_home else "✈️"
        colour = "#1a7f4b" if is_home else "#1565c0"
        seed = sum(ord(c) for c in team)   # deterministic per team name
        players = _get_squad_data(team, seed)

        st.markdown(
            f"<div style='border-top:4px solid {colour}; border-radius:4px; "
            f"padding:4px 0 12px 0; margin-bottom:8px;'>"
            f"<span style='font-size:1.1rem; font-weight:700;'>{icon} {team}</span>"
            f"</div>",
            unsafe_allow_html=True,
        )

        # Summary counts
        fit_count      = sum(1 for p in players if p["status"] == _STATUS_FIT)
        injured_count  = sum(1 for p in players if p["status"] == _STATUS_INJURED)
        susp_count     = sum(1 for p in players if p["status"] == _STATUS_SUSPENDED)
        doubt_count    = sum(1 for p in players if p["status"] == _STATUS_DOUBTFUL)

        s1, s2, s3, s4 = st.columns(4)
        s1.metric("✅ Fit",        fit_count)
        s2.metric("🤕 Injured",   injured_count)
        s3.metric("🟥 Suspended", susp_count)
        s4.metric("⚠️ Doubtful",  doubt_count)

        st.markdown("")

        # Build player table HTML
        pos_order = {"GK": 0, "DEF": 1, "MID": 2, "FWD": 3}
        sorted_players = sorted(players, key=lambda p: pos_order.get(p["pos"], 9))

        def _rating_colour(r: float) -> str:
            if r >= 8.0:   return "#198754"
            if r >= 6.5:   return "#fd7e14"
            return "#dc3545"

        def _status_colour(s: str) -> str:
            return {
                _STATUS_FIT:       "#198754",
                _STATUS_INJURED:   "#dc3545",
                _STATUS_SUSPENDED: "#c0392b",
                _STATUS_DOUBTFUL:  "#fd7e14",
            }.get(s, "#6c757d")

        rows_html = ""
        for p in sorted_players:
            rc = _rating_colour(p["rating"])
            sc = _status_colour(p["status"])
            goals_str   = f"{p['goals']}⚽" if p["goals"] > 0 else "—"
            assists_str = f"{p['assists']}🎯" if p["assists"] > 0 else "—"
            rows_html += (
                f"<tr style='border-bottom:1px solid #f0f0f0;'>"
                f"<td style='padding:6px 8px; color:#57606a; font-size:0.8rem;'>{p['no']}</td>"
                f"<td style='padding:6px 8px; font-weight:600;'>{p['name']}</td>"
                f"<td style='padding:6px 8px; color:#57606a; font-size:0.8rem;'>{p['pos']}</td>"
                f"<td style='padding:6px 8px; font-weight:700; color:{rc};'>{p['rating']}</td>"
                f"<td style='padding:6px 8px; text-align:center;'>{goals_str}</td>"
                f"<td style='padding:6px 8px; text-align:center;'>{assists_str}</td>"
                f"<td style='padding:6px 8px; font-size:0.82rem; color:{sc}; font-weight:600;'>{p['status']}</td>"
                f"</tr>"
            )

        table_html = (
            "<table style='width:100%; border-collapse:collapse; font-size:0.88rem;'>"
            "<thead><tr style='background:#f7f8fa;'>"
            "<th style='padding:6px 8px; text-align:left; color:#57606a; font-weight:600;'>#</th>"
            "<th style='padding:6px 8px; text-align:left; color:#57606a; font-weight:600;'>Player</th>"
            "<th style='padding:6px 8px; text-align:left; color:#57606a; font-weight:600;'>Pos</th>"
            "<th style='padding:6px 8px; text-align:left; color:#57606a; font-weight:600;'>Rating</th>"
            "<th style='padding:6px 8px; text-align:center; color:#57606a; font-weight:600;'>Goals</th>"
            "<th style='padding:6px 8px; text-align:center; color:#57606a; font-weight:600;'>Assists</th>"
            "<th style='padding:6px 8px; text-align:left; color:#57606a; font-weight:600;'>Next Match</th>"
            "</tr></thead>"
            f"<tbody>{rows_html}</tbody>"
            "</table>"
        )
        st.markdown(table_html, unsafe_allow_html=True)

        # Unavailable players callout
        unavail = [p for p in players if p["status"] != _STATUS_FIT]
        if unavail:
            st.markdown("")
            names = ", ".join(f"**{p['name']}** ({p['status']})" for p in unavail)
            st.warning(f"⚠️ Unavailable for next match: {names}")
        else:
            st.success("All players fit and available for the next match.")

    with sq1:
        _render_team_squad(home_team, is_home=True)
    with sq2:
        _render_team_squad(away_team, is_home=False)

    st.caption(
        "⚠️ Player ratings and availability shown here are simulated for demonstration purposes. "
        "In a production system these would be pulled from a live football data API."
    )


# ---------------------------------------------------------------------------
# Page layout
# ---------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(
        page_title="Premier League Predictor",
        page_icon="⚽",
        layout="wide",
    )

    # ------------------------------------------------------------------ Header
    st.title("⚽ Premier League Match Outcome Predictor")
    st.markdown(
        "Select the **home team** and **away team**, then click **Predict Outcome** "
        "to get a data-driven prediction from a trained **Random Forest** model."
    )
    st.caption(
        "⚠️ Predictions use historical match data only (form, H2H, home/away record, "
        "rest days, goal averages). No betting odds or real-time data are used."
    )
    st.divider()

    # ---------------------------------------------------------- Load data/model
    df = load_match_data()
    all_teams = sorted(df["HomeTeam"].unique().tolist())

    # ------------------------------------------------------- Team selection
    col_home, col_away = st.columns(2)

    with col_home:
        st.subheader("🏠 Home Team")
        default_home = all_teams.index("Manchester City") if "Manchester City" in all_teams else 0
        home_team = st.selectbox("Select Home Team", all_teams, index=default_home, key="home")

    with col_away:
        st.subheader("✈️ Away Team")
        default_away = all_teams.index("Arsenal") if "Arsenal" in all_teams else 1
        away_team = st.selectbox("Select Away Team", all_teams, index=default_away, key="away")

    st.divider()

    # ------------------------------------------------------------ Predict button
    same_team = home_team == away_team
    if same_team:
        st.warning("Please select two different teams.")

    predict_clicked = st.button(
        "⚽ Predict Outcome",
        type="primary",
        disabled=same_team,
        use_container_width=True,
    )

    # -------------------------------------------------------- Results display
    if predict_clicked and not same_team:
        with st.spinner("Computing features and running prediction..."):
            prob_h, prob_d, prob_a = predict(home_team, away_team, df)
            reference_date = df["Date"].max() + pd.Timedelta(days=7)
            features = _compute_inference_features(df, home_team, away_team, reference_date)

        probs = {"H": prob_h, "D": prob_d, "A": prob_a}
        predicted = max(probs, key=probs.get)

        st.divider()

        # ---- Audience tabs
        tab_fans, tab_analysts, tab_coaches, tab_squad = st.tabs([
            "⚽ Football Fans",
            "📊 Analysts & Journalists",
            "🧑‍🏫 Coaches",
            "👥 Squad & Availability",
        ])

        with tab_fans:
            _render_fans_tab(home_team, away_team, prob_h, prob_d, prob_a, predicted, features)

        with tab_analysts:
            _render_analysts_tab(home_team, away_team, prob_h, prob_d, prob_a, features)

        with tab_coaches:
            _render_coaches_tab(home_team, away_team, prob_h, prob_d, prob_a, predicted, features)

        with tab_squad:
            _render_squad_tab(home_team, away_team)


if __name__ == "__main__":
    main()
