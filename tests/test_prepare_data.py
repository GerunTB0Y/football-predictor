"""
Tests for Module 1 — Data Preparation (src/prepare_data.py)

Covers:
  - Computed features are present in the processed splits.
  - Target column 'result' is restricted to {'H', 'D', 'A'}.
  - No temporal leakage: hold-out seasons are strictly later than training seasons.
  - Core pre-match features do not contain NaN after the cleaning step.
  - chronological_split raises ValueError if fewer than 3 seasons are present.
"""

import pathlib
import sys

import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prepare_data import (  # noqa: E402
    chronological_split,
    compute_features,
    load_and_clean,
)

RAW_CSV = ROOT / "data" / "premier_league.csv"
PROCESSED_DIR = ROOT / "data" / "processed"

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def cleaned_df() -> pd.DataFrame:
    """Return the full cleaned dataframe (features computed, NaN rows dropped)."""
    if not RAW_CSV.exists():
        pytest.skip(f"Raw data not found: {RAW_CSV}. Run data/create_sample_dataset.py first.")
    return load_and_clean(RAW_CSV)


@pytest.fixture(scope="module")
def splits(cleaned_df) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return chronological_split(cleaned_df)


@pytest.fixture(scope="module")
def train(splits):
    return splits[0]


@pytest.fixture(scope="module")
def validation(splits):
    return splits[1]


@pytest.fixture(scope="module")
def holdout(splits):
    return splits[2]


# ---------------------------------------------------------------------------
# 1. Expected feature columns are present
# ---------------------------------------------------------------------------

EXPECTED_FEATURES = [
    "home_form", "away_form", "form_diff",
    "home_home_record", "away_away_record",
    "h2h_home_wins", "h2h_draws",
    "home_rest_days", "away_rest_days", "rest_diff",
    "home_goals_scored_avg", "home_goals_conceded_avg",
    "away_goals_scored_avg", "away_goals_conceded_avg",
]


@pytest.mark.parametrize("col", EXPECTED_FEATURES)
def test_feature_column_present(cleaned_df, col):
    assert col in cleaned_df.columns, (
        f"Expected feature column '{col}' is missing from the cleaned DataFrame."
    )


# ---------------------------------------------------------------------------
# 2. Target variable must be strictly {'H', 'D', 'A'}
# ---------------------------------------------------------------------------

def test_result_column_values(cleaned_df):
    unique = set(cleaned_df["result"].unique())
    assert unique == {"H", "D", "A"}, (
        f"'result' column contains unexpected values: {unique}. "
        "Expected only {{'H', 'D', 'A'}}."
    )


def test_result_no_null(cleaned_df):
    assert cleaned_df["result"].isna().sum() == 0, (
        "The 'result' column must not contain NaN values."
    )


# ---------------------------------------------------------------------------
# 3. No temporal leakage — hold-out seasons are strictly after training
# ---------------------------------------------------------------------------

def test_holdout_season_after_training(train, holdout):
    max_train_season = train["Season"].max()
    min_holdout_season = holdout["Season"].min()
    assert min_holdout_season > max_train_season, (
        f"Temporal leakage: holdout season {min_holdout_season} is not "
        f"strictly after max training season {max_train_season}."
    )


def test_validation_season_after_training(train, validation):
    max_train_season = train["Season"].max()
    min_val_season = validation["Season"].min()
    assert min_val_season > max_train_season, (
        f"Temporal leakage: validation season {min_val_season} is not "
        f"strictly after max training season {max_train_season}."
    )


def test_holdout_season_after_validation(validation, holdout):
    max_val_season = validation["Season"].max()
    min_holdout_season = holdout["Season"].min()
    assert min_holdout_season > max_val_season, (
        f"Temporal leakage: holdout season {min_holdout_season} is not "
        f"strictly after max validation season {max_val_season}."
    )


# ---------------------------------------------------------------------------
# 4. Core features have no NaN after cleaning (dropna was applied)
# ---------------------------------------------------------------------------

CORE_FEATURES = ["home_form", "away_form", "home_rest_days", "away_rest_days"]


@pytest.mark.parametrize("col", CORE_FEATURES)
def test_no_nan_in_core_features(cleaned_df, col):
    nan_count = cleaned_df[col].isna().sum()
    assert nan_count == 0, (
        f"Core feature '{col}' still has {nan_count} NaN values "
        "after cleaning. Expected 0 — these rows should have been dropped."
    )


# ---------------------------------------------------------------------------
# 5. chronological_split raises ValueError with insufficient seasons
# ---------------------------------------------------------------------------

def test_split_raises_on_too_few_seasons(cleaned_df):
    # Keep only 2 seasons — should raise
    two_seasons = cleaned_df[cleaned_df["Season"].isin(
        sorted(cleaned_df["Season"].unique())[:2]
    )]
    with pytest.raises(ValueError, match="need at least 3"):
        chronological_split(two_seasons)


# ---------------------------------------------------------------------------
# 6. compute_features preserves row count and adds feature columns
# ---------------------------------------------------------------------------

def test_compute_features_adds_columns():
    """compute_features should add all expected feature columns without
    changing the number of rows."""
    if not RAW_CSV.exists():
        pytest.skip("Raw data not found.")
    raw = pd.read_csv(RAW_CSV)
    raw["Date"] = pd.to_datetime(raw["Date"])
    n_before = len(raw)
    result = compute_features(raw)
    assert len(result) == n_before, "compute_features must not drop rows."
    for col in EXPECTED_FEATURES:
        assert col in result.columns, f"Column '{col}' not added by compute_features."
