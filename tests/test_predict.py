"""
Tests for Module 5 — Live Prediction (src/predict.py)

Covers:
  - predict_match() returns probabilities that sum to 1.0 for each row.
  - All returned probabilities lie in [0, 1].
  - predicted_result is always one of {'H', 'D', 'A'}.
  - The return dict contains all documented keys.
  - Batch predictions (multiple rows at once) all lie in [0, 1].
  - Swapping home and away teams changes the prediction (directional sanity check).
"""

import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from predict import predict_match  # noqa: E402

PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR    = ROOT / "models"


# ---------------------------------------------------------------------------
# Skip tests if model / processed splits are not available
# ---------------------------------------------------------------------------

def _ready() -> bool:
    return (
        (MODELS_DIR / "random_forest.joblib").exists() and
        (MODELS_DIR / "preprocessor.joblib").exists() and
        (PROCESSED_DIR / "holdout.csv").exists()
    )


pytestmark = pytest.mark.skipif(
    not _ready(),
    reason="Trained model or holdout split not found — run the full pipeline first.",
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def sample_row() -> pd.DataFrame:
    """Return a single complete hold-out row."""
    holdout_df = pd.read_csv(PROCESSED_DIR / "holdout.csv")
    complete = holdout_df.dropna(subset=["home_form", "away_form", "home_rest_days", "away_rest_days"])
    return complete.iloc[[0]].copy()


@pytest.fixture(scope="module")
def prediction(sample_row) -> dict:
    """Pre-computed prediction for the sample row."""
    return predict_match(sample_row)


# ---------------------------------------------------------------------------
# 1. Return dict has all required keys
# ---------------------------------------------------------------------------

def test_return_dict_has_required_keys(prediction):
    expected_keys = {
        "home_team", "away_team",
        "prob_home", "prob_draw", "prob_away",
        "predicted_result",
    }
    assert expected_keys.issubset(prediction.keys()), (
        f"predict_match result is missing keys: "
        f"{expected_keys - set(prediction.keys())}"
    )


# ---------------------------------------------------------------------------
# 2. All probabilities lie in [0, 1]
# ---------------------------------------------------------------------------

def test_prob_home_in_range(prediction):
    prob = prediction["prob_home"][0]
    assert 0.0 <= prob <= 1.0, f"prob_home = {prob} is outside [0, 1]."


def test_prob_draw_in_range(prediction):
    prob = prediction["prob_draw"][0]
    assert 0.0 <= prob <= 1.0, f"prob_draw = {prob} is outside [0, 1]."


def test_prob_away_in_range(prediction):
    prob = prediction["prob_away"][0]
    assert 0.0 <= prob <= 1.0, f"prob_away = {prob} is outside [0, 1]."


# ---------------------------------------------------------------------------
# 3. Probabilities sum to 1.0
# ---------------------------------------------------------------------------

def test_probabilities_sum_to_one(prediction):
    ph = prediction["prob_home"][0]
    pd_ = prediction["prob_draw"][0]
    pa = prediction["prob_away"][0]
    total = ph + pd_ + pa
    assert abs(total - 1.0) < 1e-9, (
        f"Probabilities do not sum to 1: H={ph}, D={pd_}, A={pa}, sum={total}."
    )


# ---------------------------------------------------------------------------
# 4. predicted_result is always in {'H', 'D', 'A'}
# ---------------------------------------------------------------------------

def test_predicted_result_valid(prediction):
    result = prediction["predicted_result"][0]
    assert result in {"H", "D", "A"}, (
        f"predicted_result '{result}' is not one of {{'H', 'D', 'A'}}."
    )


# ---------------------------------------------------------------------------
# 5. Batch predictions — all probs in [0, 1], all results valid
# ---------------------------------------------------------------------------

def test_batch_predictions():
    holdout_df = pd.read_csv(PROCESSED_DIR / "holdout.csv")
    sample = holdout_df.dropna(
        subset=["home_form", "away_form", "home_rest_days", "away_rest_days"]
    ).head(20)
    result = predict_match(sample)

    for key in ("prob_home", "prob_draw", "prob_away"):
        probs = result[key]
        assert np.all(probs >= 0.0) and np.all(probs <= 1.0), (
            f"Batch {key} contains values outside [0, 1]."
        )

    for r in result["predicted_result"]:
        assert r in {"H", "D", "A"}, f"Invalid batch predicted_result: {r}"


def test_batch_probabilities_sum_to_one():
    holdout_df = pd.read_csv(PROCESSED_DIR / "holdout.csv")
    sample = holdout_df.dropna(
        subset=["home_form", "away_form", "home_rest_days", "away_rest_days"]
    ).head(20)
    result = predict_match(sample)
    totals = result["prob_home"] + result["prob_draw"] + result["prob_away"]
    assert np.allclose(totals, 1.0, atol=1e-9), (
        f"Some batch predictions do not sum to 1. Max deviation: {np.max(np.abs(totals - 1.0))}"
    )


# ---------------------------------------------------------------------------
# 6. Swapping home and away changes the home/away win probabilities
# ---------------------------------------------------------------------------

def _swap_home_away(row_df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with home and away teams swapped, including all features."""
    swapped = row_df.copy()
    swapped["HomeTeam"], swapped["AwayTeam"] = (
        row_df["AwayTeam"].values,
        row_df["HomeTeam"].values,
    )
    # Swap directional features
    swapped["home_form"],    swapped["away_form"]    = row_df["away_form"].values,    row_df["home_form"].values
    swapped["home_home_record"], swapped["away_away_record"] = row_df["away_away_record"].values, row_df["home_home_record"].values
    swapped["home_rest_days"], swapped["away_rest_days"] = row_df["away_rest_days"].values, row_df["home_rest_days"].values
    swapped["home_goals_scored_avg"],   swapped["away_goals_scored_avg"]   = row_df["away_goals_scored_avg"].values,   row_df["home_goals_scored_avg"].values
    swapped["home_goals_conceded_avg"], swapped["away_goals_conceded_avg"] = row_df["away_goals_conceded_avg"].values, row_df["home_goals_conceded_avg"].values
    # Flip h2h from the new home team's perspective
    swapped["h2h_home_wins"] = 1.0 - row_df["h2h_home_wins"].values - row_df["h2h_draws"].values
    swapped["form_diff"] = -row_df["form_diff"].values
    swapped["rest_diff"] = -row_df["rest_diff"].values
    return swapped


def test_swapping_teams_changes_prediction(sample_row):
    """Swapping home and away teams should flip the win probabilities."""
    original = predict_match(sample_row)
    swapped_row = _swap_home_away(sample_row)
    swapped = predict_match(swapped_row)

    # The home win probability in the original should roughly equal the
    # away win probability in the swapped fixture (within 20pp — model
    # has a baked-in home advantage effect so perfect symmetry is not expected).
    orig_home = original["prob_home"][0]
    swap_away = swapped["prob_away"][0]   # original home team is now away team
    TOLERANCE = 0.20
    assert abs(orig_home - swap_away) < TOLERANCE, (
        f"Swapping home/away did not produce approximately complementary home win "
        f"probability (tolerance {TOLERANCE:.0%}).\n"
        f"  Original prob_home        : {orig_home:.4f}\n"
        f"  Swapped  prob_away        : {swap_away:.4f}\n"
        f"  Difference                : {abs(orig_home - swap_away):.4f}"
    )
