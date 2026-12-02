"""
Module 2 — Feature Engineering
================================
Transforms the cleaned CSV splits produced by Module 1 into numeric
feature matrices that are ready for model training.

Design decisions
----------------
* All pre-match features are already computed by Module 1 (form, H2H,
  rest days, home/away record, goal averages).  This module handles the
  final transformations: imputation and scaling.
* The sklearn Pipeline is fitted on the training set only and then applied
  to validation / hold-out without re-fitting.
* The full fitted pipeline is serialised to models/preprocessor.joblib.

Feature set (all numeric — no team names, no post-match data):
  - home_form              : points from last 5 matches (home team)
  - away_form              : points from last 5 matches (away team)
  - form_diff              : home_form − away_form
  - home_home_record       : home team win rate at home this season
  - away_away_record       : away team win rate away this season
  - h2h_home_wins          : H2H fraction won by home team
  - h2h_draws              : H2H fraction drawn
  - home_rest_days         : days since home team last played
  - away_rest_days         : days since away team last played
  - rest_diff              : home_rest_days − away_rest_days
  - home_goals_scored_avg  : home team avg goals scored (last 5)
  - home_goals_conceded_avg: home team avg goals conceded (last 5)
  - away_goals_scored_avg  : away team avg goals scored (last 5)
  - away_goals_conceded_avg: away team avg goals conceded (last 5)
  - home_elo / away_elo    : Elo rating before the match
  - elo_diff               : home_elo + home advantage − away_elo
  - home/away_ppg_long     : points per game over the last 38 matches
  - home/away_gd_long      : goal difference per game over the last 38 matches

Target: 'result' column — 'H', 'D', or 'A'.

Usage:
    python src/feature_engineering.py

Outputs:
    models/preprocessor.joblib
    Console: feature matrix shapes for each split
"""

import pathlib

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = pathlib.Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"

# ---------------------------------------------------------------------------
# Feature and target column names
# ---------------------------------------------------------------------------
FEATURE_COLS = [
    "home_form",
    "away_form",
    "form_diff",
    "home_home_record",
    "away_away_record",
    "h2h_home_wins",
    "h2h_draws",
    "home_rest_days",
    "away_rest_days",
    "rest_diff",
    "home_goals_scored_avg",
    "home_goals_conceded_avg",
    "away_goals_scored_avg",
    "away_goals_conceded_avg",
    # Long-run strength — the strongest predictors of the result
    "home_elo",
    "away_elo",
    "elo_diff",
    "home_ppg_long",
    "away_ppg_long",
    "home_gd_long",
    "away_gd_long",
]

TARGET_COL = "result"   # 'H', 'D', or 'A'


# ---------------------------------------------------------------------------
# Feature / target extraction
# ---------------------------------------------------------------------------

def get_feature_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Extract the feature matrix X and target y from a processed split.

    Parameters
    ----------
    df : pd.DataFrame
        A processed split (output of Module 1).

    Returns
    -------
    X : pd.DataFrame  — only FEATURE_COLS columns
    y : pd.Series     — 'H', 'D', or 'A' target
    """
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected feature columns: {missing}")
    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COL].copy()
    return X, y


# ---------------------------------------------------------------------------
# Pipeline construction
# ---------------------------------------------------------------------------

def build_pipeline() -> Pipeline:
    """Build (but do not fit) the full preprocessing pipeline.

    Pipeline steps
    --------------
    1. SimpleImputer (median) — fills NaN values (e.g. missing H2H data for
       new fixtures, or early-season home/away records).
    2. StandardScaler — zero-mean, unit-variance normalisation.  Improves
       convergence for some downstream estimators; does not hurt Random Forest
       but keeps the pipeline compatible with any scikit-learn classifier.

    Returns
    -------
    sklearn.pipeline.Pipeline (unfitted)
    """
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )


# ---------------------------------------------------------------------------
# Column name helper
# ---------------------------------------------------------------------------

def get_feature_names() -> list[str]:
    """Return the ordered list of feature names (same pre- and post-transform).

    StandardScaler and SimpleImputer do not change the number or order of
    columns, so the original FEATURE_COLS names remain valid after transform.
    """
    return FEATURE_COLS[:]


# ---------------------------------------------------------------------------
# Convenience: fit on train, transform all three splits
# ---------------------------------------------------------------------------

def fit_and_transform(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.Series, pd.Series, pd.Series, Pipeline]:
    """Fit the pipeline on the training set, transform all three splits.

    Parameters
    ----------
    train_df, validation_df, holdout_df : pd.DataFrame
        Processed splits from Module 1.

    Returns
    -------
    X_train, X_val, X_holdout : np.ndarray
    y_train, y_val, y_holdout : pd.Series
    pipeline                  : fitted Pipeline
    """
    X_train_raw, y_train = get_feature_target(train_df)
    X_val_raw,   y_val   = get_feature_target(validation_df)
    X_holdout_raw, y_holdout = get_feature_target(holdout_df)

    pipeline = build_pipeline()
    X_train   = pipeline.fit_transform(X_train_raw)   # fit only on training
    X_val     = pipeline.transform(X_val_raw)          # transform only
    X_holdout = pipeline.transform(X_holdout_raw)      # transform only

    return X_train, X_val, X_holdout, y_train, y_val, y_holdout, pipeline


# ---------------------------------------------------------------------------
# Main — run as a script
# ---------------------------------------------------------------------------

def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Load splits produced by Module 1
    train_df      = pd.read_csv(PROCESSED_DIR / "train.csv")
    validation_df = pd.read_csv(PROCESSED_DIR / "validation.csv")
    holdout_df    = pd.read_csv(PROCESSED_DIR / "holdout.csv")

    X_train, X_val, X_holdout, y_train, y_val, y_holdout, pipeline = fit_and_transform(
        train_df, validation_df, holdout_df
    )

    # Serialise the fitted pipeline
    pipeline_path = MODELS_DIR / "preprocessor.joblib"
    joblib.dump(pipeline, pipeline_path)

    feature_names = get_feature_names()

    print("\n" + "=" * 60)
    print(" Module 2 — Feature Engineering")
    print("=" * 60)
    print(f"\n Features ({len(feature_names)} total):")
    for i, name in enumerate(feature_names, 1):
        print(f"   {i:>2}. {name}")

    print(f"\n Feature matrix shapes:")
    print(f"   Train      : {X_train.shape}   |  y: {y_train.shape}")
    print(f"   Validation : {X_val.shape}   |  y: {y_val.shape}")
    print(f"   Hold-out   : {X_holdout.shape}   |  y: {y_holdout.shape}")

    # NaN check — after imputation there should be none
    for name, X in [("Train", X_train), ("Validation", X_val), ("Hold-out", X_holdout)]:
        nan_count = int(np.isnan(X).sum())
        status = "OK no NaN" if nan_count == 0 else f"FAIL {nan_count} NaN remaining"
        print(f"   NaN check  [{name}]: {status}")

    print(f"\n Preprocessor saved: {pipeline_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
