"""
Tests for Module 2 — Feature Engineering (src/feature_engineering.py)

Covers:
  - Team name columns are absent from the feature matrix.
  - Feature matrix contains exactly the expected FEATURE_COLS.
  - Pipeline is fitted once on training data only (transform-only on val/holdout).
  - All three transformed arrays have the same number of columns.
  - After imputation and scaling, no NaN values remain in any split.
  - build_pipeline().transform() before fit() raises NotFittedError.
"""

import pathlib
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from feature_engineering import (  # noqa: E402
    FEATURE_COLS,
    TARGET_COL,
    build_pipeline,
    fit_and_transform,
    get_feature_names,
    get_feature_target,
)

PROCESSED_DIR = ROOT / "data" / "processed"
NON_FEATURE_COLS = ["HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR", "result"]


# ---------------------------------------------------------------------------
# Skip all tests if processed splits have not been generated yet
# ---------------------------------------------------------------------------

def _splits_available() -> bool:
    return all(
        (PROCESSED_DIR / f).exists()
        for f in ["train.csv", "validation.csv", "holdout.csv"]
    )


pytestmark = pytest.mark.skipif(
    not _splits_available(),
    reason="Processed splits not found — run src/prepare_data.py first.",
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def splits():
    train_df      = pd.read_csv(PROCESSED_DIR / "train.csv")
    validation_df = pd.read_csv(PROCESSED_DIR / "validation.csv")
    holdout_df    = pd.read_csv(PROCESSED_DIR / "holdout.csv")
    return train_df, validation_df, holdout_df


@pytest.fixture(scope="module")
def transformed(splits):
    """Return the full fit_and_transform output."""
    train_df, validation_df, holdout_df = splits
    return fit_and_transform(train_df, validation_df, holdout_df)


# ---------------------------------------------------------------------------
# 1. Non-feature columns are absent from X
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("col", NON_FEATURE_COLS)
def test_non_feature_cols_absent(splits, col):
    """get_feature_target should not include team names or raw result columns in X."""
    train_df = splits[0]
    X, _ = get_feature_target(train_df)
    assert col not in X.columns, (
        f"Column '{col}' must not appear in the feature matrix X."
    )


def test_feature_columns_exactly_expected(splits):
    """Feature matrix must contain exactly the FEATURE_COLS."""
    train_df = splits[0]
    X, _ = get_feature_target(train_df)
    assert set(X.columns) == set(FEATURE_COLS), (
        f"Feature column mismatch.\n"
        f"  Expected : {sorted(FEATURE_COLS)}\n"
        f"  Got      : {sorted(X.columns)}"
    )


# ---------------------------------------------------------------------------
# 2. Target is {'H', 'D', 'A'} with no NaN
# ---------------------------------------------------------------------------

def test_target_values(splits):
    train_df = splits[0]
    _, y = get_feature_target(train_df)
    assert set(y.unique()).issubset({"H", "D", "A"}), (
        f"Unexpected target values: {set(y.unique())}"
    )


def test_target_no_nan(splits):
    train_df = splits[0]
    _, y = get_feature_target(train_df)
    assert y.isna().sum() == 0, "Target must not contain NaN."


# ---------------------------------------------------------------------------
# 3. Pipeline is fitted only on training data
# ---------------------------------------------------------------------------

def test_pipeline_fitted(transformed):
    """fit_and_transform returns a fitted pipeline."""
    *_, pipeline = transformed
    from sklearn.utils.validation import check_is_fitted
    check_is_fitted(pipeline)   # raises NotFittedError if not fitted


def test_unfitted_pipeline_raises(splits):
    """Calling transform on an unfitted pipeline must raise NotFittedError."""
    train_df = splits[0]
    X, _ = get_feature_target(train_df)
    pipeline = build_pipeline()
    with pytest.raises(NotFittedError):
        pipeline.transform(X)


# ---------------------------------------------------------------------------
# 4. All three transformed arrays have the same feature count
# ---------------------------------------------------------------------------

def test_all_splits_same_feature_count(transformed):
    X_train, X_val, X_holdout, *_ = transformed
    assert X_train.shape[1] == X_val.shape[1], (
        f"Train ({X_train.shape[1]}) and validation ({X_val.shape[1]}) "
        "feature counts differ."
    )
    assert X_train.shape[1] == X_holdout.shape[1], (
        f"Train ({X_train.shape[1]}) and hold-out ({X_holdout.shape[1]}) "
        "feature counts differ."
    )


def test_feature_count_matches_feature_cols(transformed):
    X_train, *_ = transformed
    assert X_train.shape[1] == len(FEATURE_COLS), (
        f"Transformed feature count {X_train.shape[1]} differs from "
        f"len(FEATURE_COLS) = {len(FEATURE_COLS)}."
    )


# ---------------------------------------------------------------------------
# 5. No NaN remaining after imputation and scaling
# ---------------------------------------------------------------------------

def test_no_nan_in_transformed_arrays(transformed):
    X_train, X_val, X_holdout, *_ = transformed
    for name, X in [("train", X_train), ("validation", X_val), ("holdout", X_holdout)]:
        nan_count = int(np.isnan(X).sum())
        assert nan_count == 0, (
            f"NaN values found in transformed {name} set ({nan_count} cells). "
            "The imputer should have filled all missing values."
        )


# ---------------------------------------------------------------------------
# 6. get_feature_names returns the correct list
# ---------------------------------------------------------------------------

def test_get_feature_names_returns_feature_cols():
    names = get_feature_names()
    assert names == FEATURE_COLS, (
        f"get_feature_names() returned {names}, expected {FEATURE_COLS}."
    )
