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

import base64
import functools
import importlib
import pathlib
import random
import re
import sys
import unicodedata
from collections import Counter

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "premier_league.csv"
TACTICS_FILE = ROOT / "data" / "manager_tactics.csv"
MODELS_DIR = ROOT / "models"
SRC_DIR = ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# Streamlit only reloads this file when the code changes, not the modules in
# src/. Reload them on every run so an update to src/ (for example after a
# git push to Streamlit Cloud) never leaves a stale copy in memory, which
# shows up as "ImportError: cannot import name ...".
import feature_engineering as _feature_engineering  # noqa: E402
import prepare_data as _prepare_data  # noqa: E402
importlib.reload(_prepare_data)
importlib.reload(_feature_engineering)

from feature_engineering import FEATURE_COLS  # noqa: E402
from prepare_data import (  # noqa: E402
    FORM_WINDOW, H2H_WINDOW,
    _points_from_result, _goals_for, _goals_against,
    _team_result, build_ratings, build_manager_stats, NEW_MANAGER_GAMES,
)


# ---------------------------------------------------------------------------
# Squads — current first-team squads from data/squads.csv
# ---------------------------------------------------------------------------
# Downloaded from each club's Wikipedia page by `python data/download_data.py
# --squads`, with each player's detailed position from their own Wikipedia
# article. Injuries are not in the data; mark them in the Squad tab.

SQUADS_FILE = ROOT / "data" / "squads.csv"

_STATUS_FIT = "✅ Available"

# Broad Wikipedia position -> the app's four groups
_BROAD = {"GK": "GK", "DF": "DEF", "MF": "MID", "FW": "FWD"}

ROLE_NAMES = {
    "GK": "Goalkeeper", "CB": "Centre-back", "FB": "Full-back", "WB": "Wing-back",
    "DM": "Defensive midfielder", "CM": "Central midfielder", "AM": "Attacking midfielder",
    "W": "Winger", "ST": "Striker",
}

# How well a player's role fits a pitch slot: (player role, cost). 0 = natural.
_SLOT_ACCEPTS = {
    "GK": [("GK", 0)],
    "CB": [("CB", 0), ("FB", 2), ("DM", 3)],
    "FB": [("FB", 0), ("CB", 2), ("W", 3)],
    "WB": [("FB", 0), ("W", 1), ("CM", 3)],
    "DM": [("DM", 0), ("CM", 1), ("CB", 3)],
    "CM": [("CM", 0), ("DM", 1), ("AM", 1)],
    "AM": [("AM", 0), ("CM", 1), ("W", 1), ("ST", 2)],
    "W":  [("W", 0), ("AM", 1), ("ST", 2), ("FB", 4)],
    "ST": [("ST", 0), ("W", 2), ("AM", 2)],
}
NO_FIT = 99


def slot_cost(slot: str, player: dict) -> float:
    """Lower is better. A player's secondary roles cost a little more than their main one."""
    best = NO_FIT
    for rank, role in enumerate(player["roles"]):
        for accepted, cost in _SLOT_ACCEPTS[slot]:
            if role == accepted:
                best = min(best, cost + 0.5 * rank)
    return best


def load_squads() -> dict[str, list[dict]]:
    return _load_squads(data_version())


@st.cache_data(show_spinner=False)
def _load_squads(version: str) -> dict[str, list[dict]]:
    if not SQUADS_FILE.exists():
        return {}
    df = pd.read_csv(SQUADS_FILE, keep_default_na=False)
    squads: dict[str, list[dict]] = {}
    for r in df.to_dict("records"):
        roles = [x for x in str(r["Roles"]).split("/") if x] or [r["Role"]]
        squads.setdefault(r["Club"], []).append({
            "no": int(r["No"]) if str(r["No"]).isdigit() else "",
            "name": r["Name"],
            "pos": _BROAD.get(r["Pos"], "MID"),
            "detail": roles[0],
            "roles": roles,
            "club_apps": int(r["ClubCaps"] or 0),
            "caps": int(r["IntCaps"] or 0),
            # Rough "established player" score for suggesting a starting XI
            "standing": int(r["ClubCaps"] or 0) + int(r["IntCaps"] or 0),
        })
    return squads


def squads_updated() -> str | None:
    if not SQUADS_FILE.exists():
        return None
    df = pd.read_csv(SQUADS_FILE, usecols=lambda c: c == "Fetched", keep_default_na=False)
    return str(df["Fetched"].iloc[0]) if "Fetched" in df.columns and len(df) else None


def formation_slots(formation: str) -> list[str]:
    """Role of each outfield position, in the same order as formation_spots()."""
    lines = [int(n) for n in formation.split("-")]
    back = lines[0]
    slots: list[str] = []
    for i, count in enumerate(lines):
        first, last = i == 0, i == len(lines) - 1
        if first:
            slots += {3: ["CB"] * 3, 4: ["FB", "CB", "CB", "FB"],
                      5: ["WB", "CB", "CB", "CB", "WB"]}.get(count, ["CB"] * count)
        elif last:
            slots += {1: ["ST"], 2: ["ST", "ST"], 3: ["W", "ST", "W"]}.get(count, ["ST"] * count)
        elif i == 1:   # first midfield line
            slots += {1: ["DM"], 2: ["DM", "DM"], 3: ["CM", "DM", "CM"],
                      4: ["WB", "CM", "CM", "WB"] if back == 3 else ["W", "CM", "CM", "W"],
                      5: ["WB", "CM", "DM", "CM", "WB"]}.get(count, ["CM"] * count)
        else:          # advanced midfield line
            slots += {1: ["AM"], 2: ["AM", "AM"], 3: ["W", "AM", "W"],
                      4: ["W", "AM", "AM", "W"]}.get(count, ["AM"] * count)
    return slots


def suggest_xi(players: list[dict], formation: str, chosen: list[str] | None = None) -> list[dict]:
    """Fill each position with the best-fitting player.

    Players in `chosen` are placed first; any open positions are then filled
    from the rest of the squad. Ties go to the more established player
    (appearances for the club plus international caps).
    """
    slots = ["GK"] + formation_slots(formation)
    ranked = sorted(players, key=lambda p: -p["standing"])
    pools = [[p for p in ranked if p["name"] in set(chosen)]] if chosen else []
    pools.append(ranked)

    xi: list[dict | None] = [None] * len(slots)
    used: set[str] = set()
    for pool in pools:
        for level in (0, 0.5, 1, 1.5, 2, 2.5, 3, 4, NO_FIT - 1):
            for i, slot in enumerate(slots):
                if xi[i] is not None:
                    continue
                for p in pool:
                    if p["name"] not in used and slot_cost(slot, p) <= level:
                        xi[i] = dict(p, slot=slot)
                        used.add(p["name"])
                        break
    return [p for p in xi if p is not None]


# ---------------------------------------------------------------------------
# Data loading — cached so it only runs once per session
# ---------------------------------------------------------------------------

def data_version() -> str:
    """Changes whenever the data or model files change on disk.

    Passed into every cached function, so Streamlit's caches refresh after new
    results are downloaded or the model is retrained, without a restart.
    """
    files = [DATA_FILE, ROOT / "data" / "managers.csv", TACTICS_FILE, SQUADS_FILE, MODELS_DIR / "random_forest.joblib",
             MODELS_DIR / "preprocessor.joblib", MODELS_DIR / "metrics.json"]
    return "|".join(f"{f.name}:{f.stat().st_mtime_ns}" for f in files if f.exists())


def load_match_data() -> pd.DataFrame:
    return _load_match_data(data_version())


@st.cache_data(show_spinner="Loading match data...")
def _load_match_data(version: str) -> pd.DataFrame:
    """Load and sort the full match dataset."""
    df = pd.read_csv(DATA_FILE)
    df["Date"] = pd.to_datetime(df["Date"])
    return df.sort_values("Date").reset_index(drop=True)


def load_model_and_preprocessor():
    return _load_model_and_preprocessor(data_version())


@st.cache_resource(show_spinner="Loading model...")
def _load_model_and_preprocessor(version: str):
    """Load and cache the trained model and preprocessing pipeline."""
    try:
        model = joblib.load(MODELS_DIR / "random_forest.joblib")
        preprocessor = joblib.load(MODELS_DIR / "preprocessor.joblib")
    except Exception as exc:
        # Almost always a scikit-learn version mismatch: a saved model only loads
        # with the scikit-learn version that trained it.
        import sklearn
        trained_with = load_metrics().get("sklearn_version", "unknown")
        st.error(
            "The prediction model couldn't be loaded. It was trained with scikit-learn "
            f"{trained_with}, but this server has {sklearn.__version__}. Make the versions "
            "match in requirements.txt (or retrain the model), then reboot the app."
        )
        st.caption(f"Details: {type(exc).__name__}: {exc}")
        st.stop()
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
        "W": ("#34d399", "W"),
        "D": ("#fb923c", "D"),
        "L": ("#f87171", "L"),
    }
    colour, text = cfg.get(result, ("#94a3b8", "?"))
    return (
        f"<span style='display:inline-block; width:28px; height:28px; "
        f"border-radius:50%; background:{colour}; color:#0a1020; "
        f"text-align:center; line-height:28px; font-weight:700; "
        f"font-size:0.75rem; margin:2px;'>{text}</span>"
    )


def _form_strip(results: list[str]) -> str:
    """Render a row of form badges."""
    if not results:
        return "<span style='color:var(--fp-muted);'>No data</span>"
    return "".join(_form_badge(r) for r in results)


def _metric_card(title: str, value: str, delta: str = "", colour: str = "#60a5fa") -> str:
    """Render a small metric card."""
    delta_html = (
        f"<div style='font-size:0.75rem; color:var(--fp-muted); margin-top:2px;'>{delta}</div>"
        if delta else ""
    )
    return (
        f"<div style='background:var(--fp-panel-2); border:1px solid var(--fp-border); border-radius:8px; "
        f"padding:12px 16px; text-align:center;'>"
        f"<div style='font-size:0.75rem; color:var(--fp-muted); margin-bottom:4px;'>{title}</div>"
        f"<div style='font-size:1.5rem; font-weight:700; color:{colour};'>{value}</div>"
        f"{delta_html}"
        f"</div>"
    )


def _h_bar(value: float, max_val: float, colour: str) -> str:
    """Inline horizontal mini-bar for comparison tables."""
    pct = (value / max_val * 100) if max_val > 0 else 0
    return (
        f"<div style='display:flex; align-items:center; gap:8px;'>"
        f"<div style='flex:1; background:var(--fp-border); border-radius:4px; height:10px;'>"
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
                "#34d399",
            ),
            unsafe_allow_html=True,
        )
    with mc2:
        st.markdown(
            _metric_card(
                "Home Win Rate",
                f"{hhr:.0%}" if not np.isnan(hhr) else "N/A",
                "at home this season",
                "#60a5fa",
            ),
            unsafe_allow_html=True,
        )
    with mc3:
        st.markdown(
            _metric_card(
                "Away Win Rate",
                f"{aar:.0%}" if not np.isnan(aar) else "N/A",
                "on road this season",
                "#a78bfa",
            ),
            unsafe_allow_html=True,
        )
    with mc4:
        st.markdown(
            _metric_card(
                "H2H Home Wins",
                f"{h2h_hw:.0%}" if not np.isnan(h2h_hw) else "N/A",
                "in recent meetings",
                "#fb923c",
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
        f"<th style='text-align:left; padding:8px; border-bottom:2px solid var(--fp-border);'>Metric</th>"
        f"<th style='text-align:center; padding:8px; border-bottom:2px solid var(--fp-border);'>🏠 {home_team}</th>"
        f"<th style='text-align:center; padding:8px; border-bottom:2px solid var(--fp-border);'>✈️ {away_team}</th>"
        "</tr></thead><tbody>"
    )
    for metric, hval, aval, mx in rows:
        h_safe = hval if not (isinstance(hval, float) and np.isnan(hval)) else 0.0
        a_safe = aval if not (isinstance(aval, float) and np.isnan(aval)) else 0.0
        table_html += (
            f"<tr style='border-bottom:1px solid var(--fp-border);'>"
            f"<td style='padding:8px; color:var(--fp-muted);'>{metric}</td>"
            f"<td style='padding:8px;'>{_h_bar(h_safe, mx, '#34d399')}</td>"
            f"<td style='padding:8px;'>{_h_bar(a_safe, mx, '#60a5fa')}</td>"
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
            _metric_card("Margin", f"{margin:.1%}", "over 2nd outcome", "#60a5fa"),
            unsafe_allow_html=True,
        )
        fd = features.get("form_diff", np.nan)
        st.markdown(
            _metric_card(
                "Form Diff",
                f"{fd:+.0f}" if not np.isnan(fd) else "N/A",
                "home − away pts",
                "#a78bfa" if not np.isnan(fd) and fd >= 0 else "#f87171",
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

    _render_manager_cards(home_team, away_team)
    st.divider()
    _render_tactics(home_team, away_team)
    st.divider()
    _render_lineup_changes(home_team, away_team)
    st.divider()

    st.markdown("#### 🧑‍🏫 Tactical Scouting Panel")

    # ---- Rest advantage callout
    hr = features.get("home_rest_days", np.nan)
    ar = features.get("away_rest_days", np.nan)
    rd = features.get("rest_diff", np.nan)

    if not np.isnan(rd):
        if abs(rd) <= 1:
            rest_msg = "⚖️ Both teams are equally rested."
            rest_col = "#34d399"
        elif rd > 0:
            rest_msg = f"💤 **{home_team}** has {rd:.0f} more rest days — fresher side."
            rest_col = "#34d399"
        else:
            rest_msg = f"💤 **{away_team}** has {abs(rd):.0f} more rest days — fresher side."
            rest_col = "#60a5fa"
        st.markdown(
            f"<div style='padding:12px 16px; background:rgba(34,197,94,0.10); border-left:4px solid {rest_col}; "
            f"border-radius:4px; margin-bottom:16px;'>{rest_msg}</div>",
            unsafe_allow_html=True,
        )

    # ---- Side-by-side scouting metrics
    sc1, sc2 = st.columns(2)

    def _scout_section(team_name: str, is_home: bool) -> None:
        icon = "🏠" if is_home else "✈️"
        colour = "#34d399" if is_home else "#60a5fa"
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
                _metric_card("Goals conceded avg", f"{gcc:.2f}" if not np.isnan(gcc) else "N/A", "last 5 games", "#f87171" if not np.isnan(gcc) and gcc > 1.5 else "#34d399"),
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
                _metric_card(f"{home_team} Wins", f"{h2h_home_wins:.0%}" if not np.isnan(h2h_home_wins) else "N/A", f"{round(h2h_home_wins * total) if not np.isnan(h2h_home_wins) else '?'} of {total}", "#34d399"),
                unsafe_allow_html=True,
            )
        with hh2:
            st.markdown(
                _metric_card("Draws", f"{h2h_draws:.0%}" if not np.isnan(h2h_draws) else "N/A", f"{round(h2h_draws * total) if not np.isnan(h2h_draws) else '?'} of {total}", "#94a3b8"),
                unsafe_allow_html=True,
            )
        with hh3:
            st.markdown(
                _metric_card(f"{away_team} Wins", f"{away_wins_frac:.0%}", f"{round(away_wins_frac * total)} of {total}", "#60a5fa"),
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
    "Coventry": ("COV", "#3a9ad9"),
    "Hull": ("HUL", "#f5a12d"),
    "Ipswich": ("IPS", "#0044a9"),
    "Sunderland": ("SUN", "#eb172b"),
    "Wolves": ("WOL", "#c9971e"),
    "Sheffield United": ("SHU", "#ee2737"),
    "Luton": ("LUT", "#f78f1e"),
}

# How much each unavailable starter weakens a team. This is a simple rule of
# thumb applied on top of the trained model, which has no player data.
ABSENCE_WIN_FACTOR = 0.92      # own win probability × 0.92 per missing player
ABSENCE_OPP_FACTOR = 1.06      # opponent win probability × 1.06 per missing player
ABSENCE_GOALS_FACTOR = 0.94    # own expected goals × 0.94 per missing player
SUB_COVER_WEIGHT = 0.5         # a like-for-like substitute halves the impact of an absence


def _team_style(team: str) -> tuple[str, str]:
    return TEAM_STYLE.get(team, (team[:3].upper(), "#64748b"))


def _luminance(hex_colour: str) -> float:
    h = hex_colour.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    lin = lambda c: c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)


def display_colour(team: str) -> str:
    """Club colour that stays visible on the dark background (very dark kits use their trim)."""
    colour = _team_style(team)[1]
    if _luminance(colour) >= 0.05:
        return colour
    trim = TEAM_TRIM.get(team, "#e2e8f0")
    return trim if _luminance(trim) >= 0.05 else "#e2e8f0"


def _text_on(hex_colour: str) -> str:
    """Dark or light text, whichever reads better on the given colour."""
    return "#0a1020" if _luminance(hex_colour) > 0.35 else "#ffffff"


# ---------------------------------------------------------------------------
# Club badges and player pictures
# ---------------------------------------------------------------------------
# Official crests and player photos are copyrighted, so the app draws its own
# badges and avatars. To use real images you have the rights to, drop them in
# assets/logos/ and assets/players/ (see assets/README.md) and they replace the
# drawn versions automatically.

ASSETS_DIR = ROOT / "assets"
_IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                ".webp": "image/webp", ".svg": "image/svg+xml"}

TEAM_TRIM: dict[str, str] = {
    "Arsenal": "#ffffff", "Aston Villa": "#95bfe5", "Bournemouth": "#000000",
    "Brentford": "#ffffff", "Brighton": "#ffffff", "Burnley": "#99d6ea",
    "Chelsea": "#ffffff", "Crystal Palace": "#c4122e", "Everton": "#ffffff",
    "Fulham": "#ffffff", "Leeds United": "#ffcd00", "Leicester City": "#fdbe11",
    "Liverpool": "#00b2a9", "Manchester City": "#1c2c5b", "Manchester United": "#fbe122",
    "Newcastle United": "#ffffff", "Nottingham Forest": "#ffffff", "Southampton": "#ffffff",
    "Tottenham": "#ffffff", "West Ham": "#1bb1e7",
    "Coventry": "#ffffff", "Hull": "#000000", "Ipswich": "#ffffff", "Sunderland": "#ffffff",
    "Wolves": "#231f20", "Sheffield United": "#ffffff", "Luton": "#002d62",
}


_SPECIAL_LETTERS = str.maketrans({
    "Ø": "O", "ø": "o", "Đ": "D", "đ": "d", "ı": "i", "Ł": "L", "ł": "l", "ß": "ss", "Æ": "AE", "æ": "ae",
})


def slugify(name: str) -> str:
    """'Martin Ødegaard' -> 'martin-odegaard' (used for image file names)."""
    ascii_name = unicodedata.normalize("NFKD", name.translate(_SPECIAL_LETTERS))
    ascii_name = ascii_name.encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", ascii_name.lower()).strip("-")


@functools.lru_cache(maxsize=512)
def _image_data_uri(folder: str, name: str) -> str | None:
    """Return a data URI for assets/<folder>/<slug>.<ext> if the file exists."""
    for ext, mime in _IMAGE_TYPES.items():
        path = ASSETS_DIR / folder / f"{slugify(name)}{ext}"
        if path.exists():
            return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"
    return None


def club_badge_html(team: str, size: int = 64) -> str:
    """The club's logo from assets/logos/, or a drawn shield in club colours."""
    logo = _image_data_uri("logos", team)
    if logo:
        return (f"<img src='{logo}' alt='{team} logo' "
                f"style='width:{size}px; height:{size}px; object-fit:contain;'/>")
    code, colour = _team_style(team)
    trim = TEAM_TRIM.get(team, "#ffffff")
    clip = f"shield-{slugify(team)}"
    shield = "M32 3 L59 11 V37 C59 54 46 64 32 69 C18 64 5 54 5 37 V11 Z"
    return (
        f"<svg width='{size}' height='{size * 72 // 64}' viewBox='0 0 64 72' role='img' "
        f"aria-label='{team} badge'>"
        f"<defs><clipPath id='{clip}'><path d='{shield}'/></clipPath></defs>"
        f"<path d='{shield}' fill='{colour}'/>"
        f"<rect x='0' y='44' width='64' height='7' fill='{trim}' clip-path='url(#{clip})'/>"
        f"<path d='{shield}' fill='none' stroke='{trim}' stroke-width='3'/>"
        f"<text x='32' y='36' text-anchor='middle' font-size='15' font-weight='800' "
        f"fill='#ffffff' stroke='rgba(0,0,0,0.25)' stroke-width='0.6' "
        f"font-family='sans-serif'>{code}</text></svg>"
    )


def _initials(name: str) -> str:
    parts = name.split()
    return (parts[0][0] + parts[-1][0]).upper() if len(parts) > 1 else name[:2].upper()


def player_picture_uri(team: str, player_name: str) -> str:
    """Player photo from assets/players/, or a drawn avatar with initials."""
    photo = _image_data_uri("players", player_name)
    if photo:
        return photo
    _, colour = _team_style(team)
    trim = TEAM_TRIM.get(team, "#ffffff")
    svg = (
        "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'>"
        f"<circle cx='32' cy='32' r='30' fill='{colour}' stroke='{trim}' stroke-width='4'/>"
        f"<text x='32' y='40' text-anchor='middle' font-size='22' font-weight='700' "
        f"font-family='sans-serif' fill='#ffffff'>{_initials(player_name)}</text></svg>"
    )
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def load_metrics() -> dict:
    return _load_metrics(data_version())


@st.cache_data(show_spinner=False)
def _load_metrics(version: str) -> dict:
    """Hold-out accuracy saved by src/train_model.py (empty if not trained yet)."""
    path = MODELS_DIR / "metrics.json"
    if not path.exists():
        return {}
    import json
    return json.loads(path.read_text())


def get_prediction(home_team: str, away_team: str) -> tuple[tuple[float, float, float], dict]:
    return _get_prediction(home_team, away_team, data_version())


@st.cache_data(show_spinner="Running prediction...")
def _get_prediction(home_team: str, away_team: str, version: str) -> tuple[tuple[float, float, float], dict]:
    """Model probabilities and pre-match features for a fixture (cached per pair)."""
    df = load_match_data()
    probs = predict(home_team, away_team, df)
    reference_date = df["Date"].max() + pd.Timedelta(days=7)
    features = _compute_inference_features(df, home_team, away_team, reference_date)
    return probs, features


def expected_goals(home_team: str, away_team: str) -> tuple[float, float]:
    return _expected_goals(home_team, away_team, data_version())


@st.cache_data(show_spinner=False)
def _expected_goals(home_team: str, away_team: str, version: str) -> tuple[float, float]:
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
    probs: tuple[float, float, float], home_out: float, away_out: float
) -> tuple[float, float, float]:
    """Shift the model's probabilities for missing starters (weighted, see plan_lineup)."""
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


def _season_label(start_year: int) -> str:
    return f"{start_year}/{(start_year + 1) % 100:02d}"


def get_manager_stats():
    return _get_manager_stats(data_version())


@st.cache_resource(show_spinner="Loading manager records...")
def _get_manager_stats(version: str):
    """Every manager's Premier League record, replayed from the results."""
    return build_manager_stats(load_match_data())


def manager_record(team: str) -> dict | None:
    df = load_match_data()
    return get_manager_stats().record(team, df["Date"].max() + pd.Timedelta(days=1))


# ---------------------------------------------------------------------------
# Manager tactics: usual formation and style (curated) + measured style
# ---------------------------------------------------------------------------

DEFAULT_FORMATION = "4-3-3"
STYLE_MIN_GAMES = 5            # fewer games than this is too small a sample to describe a style


def manager_tactics(team: str) -> dict | None:
    """Usual formation, alternative and style notes from data/manager_tactics.csv."""
    mgr = manager_record(team)
    if mgr is None:
        return None
    table = _load_tactics(data_version())
    return table.get(mgr["name"])


@st.cache_data(show_spinner=False)
def _load_tactics(version: str) -> dict[str, dict]:
    if not TACTICS_FILE.exists():
        return {}
    rows = pd.read_csv(TACTICS_FILE, keep_default_na=False)
    return {r["Manager"]: r for r in rows.to_dict("records")}


def team_formation(team: str) -> str:
    """The formation chosen in the Squad tab, else the manager's usual one."""
    chosen = st.session_state.get(f"formation_{team}")
    if chosen:
        return chosen
    tactics = manager_tactics(team)
    return tactics["Formation"] if tactics else DEFAULT_FORMATION


# Measured style: (label, home column, away column, which side the stat belongs to)
_STYLE_STATS = [
    ("Shots",               "HS",  "AS",  "for"),
    ("Shots on target",     "HST", "AST", "for"),
    ("Shots conceded",      "AS",  "HS",  "for"),
    ("On target conceded",  "AST", "HST", "for"),
    ("Corners won",         "HC",  "AC",  "for"),
    ("Fouls committed",     "HF",  "AF",  "for"),
    ("Yellow cards",        "HY",  "AY",  "for"),
    ("Goals scored",        "FTHG", "FTAG", "for"),
    ("Goals conceded",      "FTAG", "FTHG", "for"),
]


def manager_style(team: str) -> dict | None:
    """Per-game match stats under the current manager vs the league average."""
    return _manager_style(team, data_version())


@st.cache_data(show_spinner=False)
def _manager_style(team: str, version: str) -> dict | None:
    mgr = manager_record(team)
    df = load_match_data()
    if mgr is None or "HS" not in df.columns:
        return None
    games = df[((df["HomeTeam"] == team) | (df["AwayTeam"] == team)) & (df["Date"] >= mgr["from"])]
    if len(games) < STYLE_MIN_GAMES:
        return {"games": len(games), "rows": []}

    # League average per team per game, over the last three seasons
    recent = df[df["Season"] >= df["Season"].max() - 2]
    is_home = games["HomeTeam"] == team
    rows = []
    for label, home_col, away_col, _ in _STYLE_STATS:
        team_avg = float(np.where(is_home, games[home_col], games[away_col]).mean())
        league_avg = float((recent[home_col].mean() + recent[away_col].mean()) / 2)
        rows.append({"Stat": label, "Team": team_avg, "League": league_avg,
                     "Diff": team_avg / league_avg - 1 if league_avg else 0.0})
    return {"games": len(games), "rows": rows}


def style_tags(style: dict) -> list[str]:
    """Short plain-language labels from the measured style."""
    diff = {r["Stat"]: r["Diff"] for r in style["rows"]}
    tags = []
    if diff["Shots"] >= 0.15:
        tags.append("🔫 High shot volume")
    elif diff["Shots"] <= -0.15:
        tags.append("Few shots")
    if diff["Shots conceded"] <= -0.15:
        tags.append("🧱 Restricts chances")
    elif diff["Shots conceded"] >= 0.15:
        tags.append("Concedes lots of shots")
    shot_acc = (1 + diff["Shots on target"]) / (1 + diff["Shots"]) - 1
    if shot_acc >= 0.10:
        tags.append("🎯 Good shot quality")
    if diff["Corners won"] >= 0.15:
        tags.append("📐 Territorial, wide attacks")
    if diff["Fouls committed"] >= 0.12:
        tags.append("💪 Physical, fouls a lot")
    elif diff["Fouls committed"] <= -0.12:
        tags.append("🧘 Disciplined, few fouls")
    if diff["Yellow cards"] >= 0.20:
        tags.append("🟨 Card-prone")
    return tags


def formation_spots(formation: str) -> list[tuple[int, int]]:
    """Pitch coordinates for the GK plus each line of a formation like '3-4-2-1'."""
    lines = [int(n) for n in formation.split("-")]
    spots = [(40, 130)]
    xs = np.linspace(120, 370, len(lines)) if len(lines) > 1 else [245]
    for x, count in zip(xs, lines):
        ys = np.linspace(40, 220, count) if count > 1 else [130]
        if count == 2:
            ys = [85, 175]
        spots += [(int(x), int(y)) for y in ys]
    return spots


def _render_match_header(home_team: str, away_team: str, features: dict) -> None:
    def _side(team: str, venue: str, last5: list[str]) -> str:
        mgr = manager_record(team)
        mgr_line = (
            f"<div style='font-size:0.8rem; color:var(--fp-muted); margin-top:2px;'>👔 {mgr['name']}"
            f"{' (caretaker)' if mgr['caretaker'] else ''}</div>" if mgr else ""
        )
        return (
            f"<div style='text-align:center; flex:1;'>"
            f"<div style='margin:0 auto 6px; height:76px; display:flex; align-items:center; "
            f"justify-content:center;'>{club_badge_html(team, 66)}</div>"
            f"<div style='font-size:1.15rem; font-weight:700;'>{team}</div>"
            f"{mgr_line}"
            f"<div style='font-size:0.8rem; color:var(--fp-muted); margin:2px 0 6px;'>{venue}</div>"
            f"<div>{_form_strip(last5)}</div>"
            f"</div>"
        )

    home_glow, away_glow = display_colour(home_team), display_colour(away_team)
    st.markdown(
        "<div class='fp-scoreboard' style='display:flex; align-items:center; gap:12px; padding:22px 12px; "
        f"background: linear-gradient(90deg, {home_glow}38 0%, var(--fp-panel) 38%, "
        f"var(--fp-panel) 62%, {away_glow}38 100%);'>"
        + _side(home_team, "Home", features.get("home_last5", []))
        + "<div class='fp-vs'>VS</div>"
        + _side(away_team, "Away", features.get("away_last5", []))
        + "</div>",
        unsafe_allow_html=True,
    )


def _render_outcome_bar(home_team: str, away_team: str, probs: tuple[float, float, float]) -> None:
    prob_h, prob_d, prob_a = probs
    home_c, away_c = display_colour(home_team), display_colour(away_team)
    if home_c == away_c:                      # two clubs in the same colour
        away_c = "#e2e8f0"
    outcomes = [
        (f"{home_team} win", prob_h, home_c),
        ("Draw", prob_d, "#64748b"),
        (f"{away_team} win", prob_a, away_c),
    ]
    label, conf, _ = max(outcomes, key=lambda o: o[1])
    if conf >= 0.55:
        conf_text, conf_colour = "High confidence", "#34d399"
    elif conf >= 0.40:
        conf_text, conf_colour = "Moderate confidence", "#fbbf24"
    else:
        conf_text, conf_colour = "Too close to call", "#f87171"

    segments = "".join(
        f"<div style='width:{p * 100:.1f}%; background:{c}; color:{_text_on(c)}; height:42px; "
        f"display:flex; align-items:center; justify-content:center; font-size:0.95rem; "
        f"font-weight:800; white-space:nowrap; overflow:hidden;'>{p:.0%}</div>"
        for _, p, c in outcomes
    )
    legend = "".join(
        f"<span style='margin-right:16px; font-size:0.82rem; color:var(--fp-muted);'>"
        f"<span style='display:inline-block; width:10px; height:10px; border-radius:2px; "
        f"background:{c}; margin-right:5px;'></span>{name}</span>"
        for name, _, c in outcomes
    )
    st.markdown(
        f"<div style='display:flex; justify-content:space-between; align-items:baseline; "
        f"flex-wrap:wrap; gap:4px; margin-bottom:8px;'>"
        f"<span style='font-size:1.5rem; font-weight:800;'>{label}</span>"
        f"<span style='color:{conf_colour}; font-weight:600;'>{conf:.0%} · {conf_text}</span></div>"
        f"<div style='display:flex; gap:3px; border-radius:10px; overflow:hidden;'>{segments}</div>"
        f"<div style='margin-top:8px;'>{legend}</div>",
        unsafe_allow_html=True,
    )


def _render_key_numbers(home_team: str, away_team: str, home_out: float, away_out: float) -> None:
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
        if metrics and "backtest_accuracy" in metrics:
            acc, base = metrics["backtest_accuracy"], metrics["backtest_home_pick"]
            seasons = metrics["backtest_seasons"]
            gap = round((acc - base) * 100)
            st.metric("Model accuracy", f"{acc:.0%}",
                      f"{gap:+d} pts vs always-home" if gap else None)
            st.caption(
                f"Average over {len(seasons)} seasons ({_season_label(seasons[0])}–"
                f"{_season_label(seasons[-1])}). Latest season: "
                f"{metrics['holdout_accuracy']:.0%} vs {metrics['home_pick_baseline']:.0%}."
            )
        elif metrics:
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
    home_plan, away_plan = plan_lineup(home_team), plan_lineup(away_team)
    home_out, away_out = home_plan["penalty"], away_plan["penalty"]
    probs = adjust_for_absences(model_probs, home_out, away_out)

    _render_match_header(home_team, away_team, features)
    with st.container(border=True):
        _render_outcome_bar(home_team, away_team, probs)
        notes = [
            _absence_summary(team, plan)
            for team, plan in ((home_team, home_plan), (away_team, away_plan))
            if plan["changes"]
        ]
        if notes:
            st.caption("Adjusted for missing starters: " + " · ".join(notes)
                       + ". Change them in the Squad tab.")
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

# Pitch positions come from the manager's usual formation (formation_spots).
# Players fill the lines in squad order (GK, defenders, midfielders, forwards),
# so in a back three the fourth defender plays as a wing-back.


FORMATION_CHOICES = ["4-3-3", "4-2-3-1", "4-4-2", "4-1-4-1", "4-4-1-1", "4-2-2-2", "4-3-1-2",
                     "3-4-2-1", "3-4-3", "3-5-2", "5-3-2"]


def _xi_key(team: str, formation: str) -> str:
    return f"xi_{team}_{formation}"


def _squad(team: str) -> list[dict]:
    """The squad with a starting XI (in pitch order, role "XI") and everyone else ("Bench").

    The XI is the coach's pick from the Squad tab if there is one, otherwise a
    suggestion that fits players to the manager's formation by position.
    """
    players = load_squads().get(team, [])
    if not players:
        return []
    formation = team_formation(team)
    chosen = st.session_state.get(_xi_key(team, formation))
    xi = suggest_xi(players, formation, chosen)
    in_xi = {p["name"] for p in xi}
    order = {"GK": 0, "DEF": 1, "MID": 2, "FWD": 3}
    bench = sorted((p for p in players if p["name"] not in in_xi),
                   key=lambda p: (order[p["pos"]], -p["standing"]))
    return [dict(p, role="XI") for p in xi] + [dict(p, role="Bench") for p in bench]


def _unavailable_players(team: str) -> list[str]:
    """Players marked out for the next match (set in the Squad tab; empty by default)."""
    return st.session_state.setdefault(f"out_{team}", [])


def plan_lineup(team: str) -> dict:
    """Work out the matchday XI: replace each missing starter with the
    best-fitting available player from the rest of the squad.

    Returns
    -------
    dict with
      xi      : 11 player dicts in pitch order; a replacement has "sub_for" set,
                an uncovered gap has "missing" set
      changes : list of (player out, player in or None, position description)
      bench   : squad players still available and not starting
      penalty : weighted number of missing starters (a natural replacement
                counts half, an out-of-position one three quarters)
    """
    out = set(_unavailable_players(team))
    players = _squad(team)
    starters = [p for p in players if p["role"] == "XI"]
    available = sorted((p for p in players if p["role"] == "Bench" and p["name"] not in out),
                       key=lambda p: -p["standing"])

    xi, changes, penalty = [], [], 0.0
    for starter in starters:
        if starter["name"] not in out:
            xi.append(starter)
            continue
        slot = starter["slot"]
        cover = min(available, key=lambda b: (slot_cost(slot, b), -b["standing"]), default=None)
        cost = slot_cost(slot, cover) if cover else NO_FIT
        where = ROLE_NAMES[slot]
        if cover and cost <= 4:
            available.remove(cover)
            xi.append(dict(cover, sub_for=starter["name"], slot=slot))
            natural = cost <= 1.5
            changes.append((starter["name"], cover["name"],
                            where if natural else f"{where}, out of position"))
            penalty += SUB_COVER_WEIGHT if natural else 0.75
        else:
            xi.append(dict(starter, missing=True))
            changes.append((starter["name"], None, where))
            penalty += 1.0
    return {"xi": xi, "changes": changes, "bench": available, "penalty": penalty}


def _absence_summary(team: str, plan: dict) -> str:
    covered = sum(1 for _, sub, _ in plan["changes"] if sub)
    text = f"{team} {len(plan['changes'])} out"
    if covered:
        text += f" ({covered} replaced)"
    return text


def _pitch_svg(team: str, xi: list[dict]) -> str:
    _, colour = _team_style(team)
    lines = "rgba(255,255,255,0.45)"
    dots = ""
    formation = team_formation(team)
    for i, ((x, y), p) in enumerate(zip(formation_spots(formation), xi)):
        surname = p["name"].split()[-1]
        photo = _image_data_uri("players", p["name"])
        if p.get("missing"):        # nobody to cover: grey, dashed
            fill, ring, ring_w, dash = "#8c959f", "#ffffff", 2, " stroke-dasharray='4 3'"
            num_fill, label = "#ffffff", f"{surname} ✕"
        elif p.get("sub_for"):      # replacement: white shirt with club-colour ring
            fill, ring, ring_w, dash = "#ffffff", colour, 3, ""
            num_fill, label = colour, f"↑ {surname}"
        else:
            fill, ring, ring_w, dash = colour, "#ffffff", 2, ""
            num_fill, label = "#ffffff", surname

        if photo and not p.get("missing"):
            # Face in a circle, ring shows starter/replacement, small shirt-number tag
            clip = f"face-{slugify(team)}-{i}"
            marker = (
                f"<clipPath id='{clip}'><circle cx='{x}' cy='{y}' r='16'/></clipPath>"
                f"<circle cx='{x}' cy='{y}' r='16' fill='#ffffff'/>"
                f"<image href='{photo}' x='{x - 16}' y='{y - 16}' width='32' height='32' "
                f"preserveAspectRatio='xMidYMid slice' clip-path='url(#{clip})'/>"
                f"<circle cx='{x}' cy='{y}' r='16' fill='none' stroke='{ring if p.get('sub_for') else colour}' "
                f"stroke-width='{ring_w + 1}'/>"
                f"<circle cx='{x + 13}' cy='{y - 12}' r='7' fill='{colour}' stroke='#ffffff'/>"
                f"<text x='{x + 13}' y='{y - 9}' text-anchor='middle' font-size='8' "
                f"font-weight='700' fill='#ffffff'>{p['no']}</text>"
            )
        else:
            marker = (
                f"<circle cx='{x}' cy='{y}' r='16' fill='{fill}' stroke='{ring}' "
                f"stroke-width='{ring_w}'{dash}/>"
                f"<text x='{x}' y='{y + 4}' text-anchor='middle' font-size='11' font-weight='700' "
                f"fill='{num_fill}'>{p['no']}</text>"
            )
        dots += (
            marker
            + f"<text x='{x}' y='{y + 30}' text-anchor='middle' font-size='10.5' fill='#f8fafc' "
            f"font-weight='600' paint-order='stroke' stroke='rgba(5,46,22,0.85)' stroke-width='3'>"
            f"{label}</text>"
        )
    # Mown-grass stripes
    stripes = "".join(
        f"<rect x='{1 + i * 48.6:.1f}' y='1' width='48.6' height='260' fill='#1a6b3a'/>"
        for i in range(0, 9, 2)
    )
    return (
        f"<svg viewBox='0 0 440 262' width='100%' role='img' aria-label='{team} matchday line-up on a pitch' "
        f"style='border-radius:10px; box-shadow:0 8px 24px rgba(0,0,0,0.35);'>"
        f"<defs><clipPath id='pitch-{slugify(team)}'><rect x='1' y='1' width='438' height='260' rx='8'/>"
        f"</clipPath></defs>"
        f"<rect x='1' y='1' width='438' height='260' rx='8' fill='#14532d'/>"
        f"<g clip-path='url(#pitch-{slugify(team)})'>{stripes}</g>"
        f"<rect x='1' y='1' width='438' height='260' rx='8' fill='none' stroke='{lines}'/>"
        f"<line x1='290' y1='1' x2='290' y2='261' stroke='{lines}'/>"
        f"<circle cx='290' cy='131' r='32' fill='none' stroke='{lines}'/>"
        f"<rect x='1' y='76' width='60' height='110' fill='none' stroke='{lines}'/>"
        f"<rect x='1' y='106' width='22' height='50' fill='none' stroke='{lines}'/>"
        f"<text x='432' y='18' text-anchor='end' font-size='12' font-weight='800' "
        f"fill='#bbf7d0'>{formation}</text>"
        f"{dots}</svg>"
    )


def _bench_strip(team: str, plan: dict, out: list[str]) -> str:
    """Chips for everyone not starting: coming in, available or unavailable."""
    _, colour = _team_style(team)
    used = {sub for _, sub, _ in plan["changes"] if sub}
    chips = ""
    for p in (p for p in _squad(team) if p["role"] == "Bench"):
        if p["name"] in used:
            chip = display_colour(team)
            style = f"background:{chip}; color:{_text_on(chip)}; border:1px solid {chip};"
            note = " · starting"
        elif p["name"] in out:
            style = ("background:transparent; color:var(--fp-muted); border:1px dashed var(--fp-border); "
                     "text-decoration:line-through;")
            note = ""
        else:
            style = "background:var(--fp-panel-2); color:var(--fp-text); border:1px solid var(--fp-border);"
            note = ""
        chips += (
            f"<span style='display:inline-block; {style} border-radius:14px; padding:3px 10px; "
            f"margin:3px 4px 3px 0; font-size:0.78rem;'>{p['no']} {p['name'].split()[-1]} "
            f"<span style='opacity:0.75;'>{p['detail']}{note}</span></span>"
        )
    return (f"<div style='margin:6px 0 4px;'><b style='font-size:0.85rem;'>Rest of the squad</b>"
            f"<br>{chips}</div>")


def _team_title(team: str, prefix: str = "") -> str:
    """Small badge + team name, for card headings."""
    return (
        f"<div style='display:flex; align-items:center; gap:10px; margin-bottom:6px;'>"
        f"{club_badge_html(team, 30)}"
        f"<span style='font-weight:700; font-size:1.02rem;'>{prefix} {team}</span></div>"
    )


def _render_manager_cards(home_team: str, away_team: str) -> None:
    """Coach view: each manager's time in charge and record at the club."""
    st.markdown("#### 👔 Managers")
    for col, team, icon in zip(st.columns(2), (home_team, away_team), ("🏠", "✈️")):
        mgr = manager_record(team)
        with col, st.container(border=True):
            st.markdown(_team_title(team, icon), unsafe_allow_html=True)
            if mgr is None:
                st.caption("No manager data for this club.")
                continue
            badges = []
            if mgr["caretaker"]:
                badges.append("🟡 Caretaker")
            if mgr["games"] < NEW_MANAGER_GAMES:
                badges.append("🆕 New in the job")
            st.markdown(f"**{mgr['name']}**" + (" · " + " · ".join(badges) if badges else ""))
            st.caption(f"In charge since {mgr['from']:%d %b %Y}")

            m1, m2, m3 = st.columns(3)
            m1.metric("League games", mgr["games"])
            ppg = mgr["points"] / mgr["games"] if mgr["games"] else float("nan")
            m2.metric("Points / game", f"{ppg:.2f}" if mgr["games"] else "—")
            m3.metric("Total PL games", mgr["pl_games"], help="Premier League games at all clubs since 2005/06")
            if mgr["games"]:
                st.markdown(
                    f"Record at {team}: **{mgr['wins']}W {mgr['draws']}D {mgr['losses']}L**"
                    f" &nbsp; {_form_strip(mgr['last5'])}",
                    unsafe_allow_html=True,
                )
                recent_pts = sum(3 if r == "W" else 1 if r == "D" else 0 for r in mgr["last5"])
                if len(mgr["last5"]) == 5 and recent_pts <= 3:
                    st.warning(f"Under pressure: {recent_pts} pts from the last 5 games.")
    st.caption(
        "Counted from Premier League games since 2005/06 only. Manager stats are shown for "
        "context; testing showed they did not improve the model's accuracy, so the "
        "prediction does not use them."
    )


def _formation_only_svg(team: str) -> str:
    """Pitch showing just the formation's positions (for clubs without squad data)."""
    formation = team_formation(team)
    lines = [int(n) for n in formation.split("-")]
    roles = ["GK"]
    for i, count in enumerate(lines):
        role = "DEF" if i == 0 else "FWD" if i == len(lines) - 1 else "MID"
        roles += [role] * count
    return _pitch_svg(team, [{"no": "", "name": r} for r in roles])


def _render_tactics(home_team: str, away_team: str) -> None:
    """Coach view: usual formation and style, plus style measured from match stats."""
    st.markdown("#### 🧠 Tactics")
    for col, team, icon in zip(st.columns(2), (home_team, away_team), ("🏠", "✈️")):
        mgr, tactics, style = manager_record(team), manager_tactics(team), manager_style(team)
        with col, st.container(border=True):
            st.markdown(_team_title(team, icon), unsafe_allow_html=True)
            if mgr is None:
                st.caption("No manager data for this club.")
                continue

            if tactics:
                st.markdown(
                    f"<div style='display:flex; gap:8px; align-items:center; flex-wrap:wrap; "
                    f"margin-bottom:6px;'>"
                    f"<span style='background:var(--fp-accent); color:#052e16; border-radius:6px; "
                    f"padding:3px 10px; font-weight:800;'>{tactics['Formation']}</span>"
                    f"<span style='color:var(--fp-muted); font-size:0.85rem;'>usual · also "
                    f"<b>{tactics['Alternative']}</b></span></div>",
                    unsafe_allow_html=True,
                )
                st.markdown(f"**{mgr['name']}'s style:** {tactics['Style']}.")
                st.caption(f"Confidence: {tactics['Confidence']} (curated from public coverage of "
                           "their career, not from match data)")
            else:
                st.caption(f"No tactical profile for {mgr['name']} yet. "
                           "Add one to data/manager_tactics.csv.")

            st.markdown("**Measured style** (per game, vs league average)")
            if not style or not style["rows"]:
                n = style["games"] if style else 0
                st.caption(f"Only {n} league game(s) under {mgr['name']} so far; "
                           f"needs at least {STYLE_MIN_GAMES} to measure a style.")
                continue
            tags = style_tags(style)
            if tags:
                st.markdown(" ".join(
                    f"<span style='display:inline-block; background:rgba(56,189,248,0.12); color:#d6ecff; "
                    f"border:1px solid rgba(56,189,248,0.35); border-radius:12px; padding:2px 9px; margin:2px 4px 2px 0; "
                    f"font-size:0.8rem;'>{t}</span>" for t in tags), unsafe_allow_html=True)
            table = pd.DataFrame(style["rows"])
            table["Diff"] = table["Diff"] * 100
            st.dataframe(
                table,
                hide_index=True,
                width="stretch",
                column_config={
                    "Stat": st.column_config.TextColumn("Per game", width=135),
                    "Team": st.column_config.NumberColumn(_team_style(team)[0], format="%.1f", width=50),
                    "League": st.column_config.NumberColumn("Avg", format="%.1f", width=45,
                                                            help="League average per team, last 3 seasons"),
                    "Diff": st.column_config.NumberColumn("vs avg", format="%+.0f%%", width=60),
                },
            )
            st.caption(f"From {style['games']} league games under {mgr['name']} at {team}.")


def _render_lineup_changes(home_team: str, away_team: str) -> None:
    """Coach view: who comes in for whom, and how much cover is left."""
    st.markdown("#### 🔁 Line-up changes")
    for col, team, icon in zip(st.columns(2), (home_team, away_team), ("🏠", "✈️")):
        plan = plan_lineup(team)
        with col, st.container(border=True):
            st.markdown(_team_title(team, icon), unsafe_allow_html=True)
            if not _squad(team):
                st.caption("No squad data for this club yet.")
                continue
            if not plan["changes"]:
                st.markdown("✅ Full-strength XI available.")
            for player_out, player_in, pos in plan["changes"]:
                if player_in:
                    st.markdown(f"🔁 **{player_in}** in for {player_out} ({pos})")
                else:
                    st.markdown(f"⚠️ No suitable {pos.lower()} available to replace **{player_out}**")
            left = Counter(p["pos"] for p in plan["bench"])
            st.caption("Available cover: " + ", ".join(
                f"{left.get(pos, 0)} {pos}" for pos in ("GK", "DEF", "MID", "FWD")))


def _render_squad_tab(home_team: str, away_team: str) -> None:
    """Formation, starting XI and availability controls, drawn on a pitch."""
    updated = squads_updated()
    st.caption(
        "Squads are each club's current first team from Wikipedia"
        + (f" (downloaded {updated})" if updated else "")
        + ". The suggested XI fits players to the manager's usual formation by position, "
        "preferring established players; change the formation or pick your own XI. "
        "Injuries are not in the data: mark unavailable players and the best replacement "
        "comes in (↑ on the pitch), and the prediction at the top updates."
    )

    teams = ((home_team, "🏠 Home"), (away_team, "✈️ Away"))
    for col, (team, venue) in zip(st.columns(2), teams):
        with col, st.container(border=True):
            st.markdown(_team_title(team, venue), unsafe_allow_html=True)
            players = load_squads().get(team, [])
            if not players:
                st.info(f"No squad data for {team}. Run `python data/download_data.py --squads`. "
                        "The prediction still works; it just can't be adjusted for missing players.")
                st.markdown(_formation_only_svg(team), unsafe_allow_html=True)
                continue

            tactics = manager_tactics(team)
            usual = [tactics["Formation"], tactics["Alternative"]] if tactics else [DEFAULT_FORMATION]
            options = list(dict.fromkeys(usual + FORMATION_CHOICES))
            st.selectbox("Formation", options, key=f"formation_{team}",
                         help="Starts on the manager's usual formation")
            formation = team_formation(team)

            xi_key = _xi_key(team, formation)
            if xi_key not in st.session_state:
                st.session_state[xi_key] = [p["name"] for p in suggest_xi(players, formation)]
            chosen = st.multiselect("Starting XI", [p["name"] for p in players], key=xi_key,
                                    max_selections=11)
            if len(chosen) < 11:
                st.caption(f"{len(chosen)} picked; the other {11 - len(chosen)} place(s) are "
                           "filled automatically.")

            out = st.multiselect("Unavailable players", [p["name"] for p in players],
                                 key=f"out_{team}", placeholder="Everyone available")
            plan = plan_lineup(team)
            st.markdown(_pitch_svg(team, plan["xi"]), unsafe_allow_html=True)
            st.markdown(_bench_strip(team, plan, out), unsafe_allow_html=True)
            uncovered = sorted(starter for starter, sub, _ in plan["changes"] if not sub)
            if uncovered:
                st.warning("No suitable replacement for: " + ", ".join(uncovered))

    # Full squad lists need the whole page width to stay readable
    for team, venue in teams:
        squad = _squad(team)
        if not squad:
            continue
        with st.expander(f"📋 {venue} · {team} — full squad ({len(squad)} players)"):
            _render_squad_table(team)


def _render_squad_table(team: str) -> None:
    out = set(_unavailable_players(team))
    plan = plan_lineup(team)
    starts_for = {sub: starter for starter, sub, _ in plan["changes"] if sub}

    def _status(p: dict) -> str:
        if p["name"] in out:
            return "❌ Out"
        if p["name"] in starts_for:
            return f"🔁 Starts for {starts_for[p['name']]}"
        return _STATUS_FIT

    players = _squad(team)
    table = pd.DataFrame([
        {
            "#": p["no"],
            "Player": p["name"],
            "Position": ROLE_NAMES.get(p["detail"], p["detail"]),
            "Also plays": ", ".join(ROLE_NAMES.get(r, r) for r in p["roles"][1:]),
            "XI": ("Starter · " + ROLE_NAMES[p["slot"]]) if p["role"] == "XI" else "",
            "Apps for club": p["club_apps"],
            "Intl caps": p["caps"],
            "Next match": _status(p),
        }
        for p in players
    ])
    table.insert(0, "Photo", [player_picture_uri(team, p["name"]) for p in players])
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        height=35 * (len(table) + 1) + 3,
        column_config={
            "Photo": st.column_config.ImageColumn("", width="small"),
            "Apps for club": st.column_config.NumberColumn(
                help="League appearances for this club (all seasons), from Wikipedia"),
            "Intl caps": st.column_config.NumberColumn(
                help="Senior international appearances, from Wikipedia"),
        },
    )


# ---------------------------------------------------------------------------
# Page layout
# ---------------------------------------------------------------------------

_STYLES = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Outfit:wght@400;600;800&family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
:root {
  --fp-bg: #0a1020; --fp-panel: #111a2e; --fp-panel-2: #172238; --fp-border: #24324d;
  --fp-text: #e7edf7; --fp-muted: #94a3b8; --fp-accent: #22c55e; --fp-accent-2: #38bdf8;
}
html, body, .stApp { font-family: 'Inter', sans-serif; }
h1, h2, h3, h4, .fp-hero-title { font-family: 'Outfit', 'Inter', sans-serif !important; letter-spacing: -0.01em; }

/* Night-sky background with soft floodlight glows */
.stApp {
  background:
    radial-gradient(900px 480px at 8% -8%, rgba(34,197,94,0.13), transparent 60%),
    radial-gradient(800px 420px at 105% 4%, rgba(56,189,248,0.11), transparent 60%),
    var(--fp-bg);
}
[data-testid="stHeader"] { background: transparent; }

/* Sidebar */
[data-testid="stSidebar"] > div:first-child {
  background: linear-gradient(180deg, #0f1a30 0%, #0a1020 100%);
  border-right: 1px solid var(--fp-border);
}

/* Bordered containers become raised cards */
[data-testid="stVerticalBlockBorderWrapper"], div[data-testid="stLayoutWrapper"] > div[class*="border"] {
  background: linear-gradient(180deg, rgba(23,34,56,0.92), rgba(17,26,46,0.92));
  border: 1px solid var(--fp-border) !important;
  border-radius: 14px !important;
  box-shadow: 0 10px 30px rgba(0,0,0,0.28);
}

/* Metrics */
[data-testid="stMetricValue"] { font-family: 'Outfit', sans-serif; font-weight: 800; color: #ffffff; }
[data-testid="stMetricLabel"] p { color: var(--fp-muted); text-transform: uppercase; letter-spacing: 0.06em; font-size: 0.74rem; }

/* Tabs as pills */
.stTabs [data-baseweb="tab-list"] { gap: 6px; background: var(--fp-panel); padding: 6px; border-radius: 12px; border: 1px solid var(--fp-border); }
.stTabs [data-baseweb="tab"] { border-radius: 9px; padding: 8px 14px; height: auto; color: var(--fp-muted); }
.stTabs [aria-selected="true"] { background: rgba(34,197,94,0.16); color: #ffffff; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }

/* Primary button */
.stButton button[kind="primary"] {
  background: linear-gradient(135deg, #22c55e, #16a34a); color: #052e16; font-weight: 800; border: 0;
  box-shadow: 0 6px 18px rgba(34,197,94,0.35);
}
.stButton button[kind="primary"]:hover { filter: brightness(1.08); color: #052e16; }

/* Expanders */
[data-testid="stExpander"] details { background: var(--fp-panel); border: 1px solid var(--fp-border); border-radius: 12px; }

/* Hero banner and scoreboard */
.fp-hero {
  position: relative; overflow: hidden; border-radius: 18px; padding: 26px 28px; margin: 4px 0 18px;
  background: linear-gradient(120deg, #0f2a1c 0%, #0f1d38 55%, #13284a 100%);
  border: 1px solid var(--fp-border); box-shadow: 0 14px 40px rgba(0,0,0,0.35);
}
.fp-hero::after {
  content: ""; position: absolute; right: -60px; top: -60px; width: 260px; height: 260px; border-radius: 50%;
  border: 2px solid rgba(255,255,255,0.08); box-shadow: 0 0 0 40px rgba(255,255,255,0.025);
}
.fp-hero-kicker { color: var(--fp-accent); font-weight: 700; letter-spacing: 0.14em; font-size: 0.74rem; text-transform: uppercase; }
.fp-hero-title { font-size: 2.1rem; font-weight: 800; color: #ffffff; margin: 4px 0 6px; line-height: 1.15; }
.fp-hero-sub { color: #b6c3d6; font-size: 0.95rem; max-width: 640px; }
.fp-pill { display: inline-block; margin: 12px 8px 0 0; padding: 4px 11px; border-radius: 999px; font-size: 0.78rem;
  background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.12); color: #dbe4f0; }
.fp-pill b { color: #ffffff; }
.fp-scoreboard { border: 1px solid var(--fp-border); border-radius: 16px; margin-bottom: 16px;
  box-shadow: 0 12px 32px rgba(0,0,0,0.3); }
.fp-vs { width: 46px; height: 46px; border-radius: 50%; display: flex; align-items: center; justify-content: center;
  font-family: 'Outfit', sans-serif; font-weight: 800; letter-spacing: 1px; color: #ffffff;
  background: radial-gradient(circle at 30% 30%, #22c55e, #15803d); box-shadow: 0 0 0 4px rgba(34,197,94,0.18); flex: none; }
@media (max-width: 640px) { .fp-hero-title { font-size: 1.6rem; } .fp-hero { padding: 20px; } }
</style>
"""


def _inject_styles() -> None:
    # Blank lines would end the HTML block in Markdown and print the CSS as text
    st.markdown(re.sub(r"\n\s*\n", "\n", _STYLES.strip()), unsafe_allow_html=True)


def _render_hero(df: pd.DataFrame) -> None:
    metrics = load_metrics()
    acc = metrics.get("backtest_accuracy")
    pills = [
        f"<span class='fp-pill'>📅 <b>{_season_label(int(df['Season'].max()))}</b> season</span>",
        f"<span class='fp-pill'>⚽ <b>{len(df):,}</b> real matches since {_season_label(int(df['Season'].min()))}</span>",
        f"<span class='fp-pill'>🕒 Results to <b>{df['Date'].max():%d %b %Y}</b></span>",
    ]
    if acc:
        pills.append(f"<span class='fp-pill'>🎯 <b>{acc:.0%}</b> accuracy over 5 seasons</span>")
    st.markdown(
        "<div class='fp-hero'>"
        "<div class='fp-hero-kicker'>Match predictor</div>"
        "<div class='fp-hero-title'>Premier League Match Predictor</div>"
        "<div class='fp-hero-sub'>Win, draw or loss probabilities from a model trained on two decades "
        "of results, with form, head-to-head, squads and each manager's tactics in one place.</div>"
        + "".join(pills) + "</div>",
        unsafe_allow_html=True,
    )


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
    _inject_styles()

    df = load_match_data()
    current_season = df["Season"].max()
    all_teams = sorted(df.loc[df["Season"] == current_season, "HomeTeam"].unique().tolist())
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
        st.caption(
            f"📅 Real Premier League results {_season_label(int(df['Season'].min()))} to "
            f"{df['Date'].max():%d %b %Y} (football-data.co.uk). Managers from Wikipedia. "
            f"Teams: {_season_label(int(current_season))} season."
        )

    # ------------------------------------------------------------ Main area
    _render_hero(df)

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
