"""
Module 5 — Live Prediction Challenge
======================================
Simulates "live" predictions by selecting real matches from the hold-out
set (the final season — never seen during training or tuning), running the
trained model on each match's feature vector, and comparing the prediction
to the actual result.

Key outputs
-----------
1. Prediction for a sample of hold-out fixtures:
   teams, predicted probabilities (H/D/A), predicted outcome, actual outcome.
2. Overall hold-out accuracy vs. training accuracy (generalisation gap check).

Usage:
    python src/predict.py

Outputs:
    Console: sample fixture predictions + hold-out accuracy summary.
"""

import pathlib
import sys

import joblib
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = pathlib.Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"

sys.path.insert(0, str(ROOT / "src"))
from feature_engineering import FEATURE_COLS  # noqa: E402


# ---------------------------------------------------------------------------
# Core prediction function
# ---------------------------------------------------------------------------

def predict_match(row_df: pd.DataFrame) -> dict:
    """Predict outcome probabilities for one or more fixtures.

    Parameters
    ----------
    row_df : pd.DataFrame
        One or more rows from a processed split (output of Module 1).
        Must include all columns in FEATURE_COLS.

    Returns
    -------
    dict with keys:
        home_team        : list of home team names
        away_team        : list of away team names
        prob_home        : np.ndarray — P(home win) for each row
        prob_draw        : np.ndarray — P(draw) for each row
        prob_away        : np.ndarray — P(away win) for each row
        predicted_result : list of predicted outcomes ('H', 'D', or 'A')
    """
    model        = joblib.load(MODELS_DIR / "random_forest.joblib")
    preprocessor = joblib.load(MODELS_DIR / "preprocessor.joblib")

    X = row_df[FEATURE_COLS].copy()
    X_transformed = preprocessor.transform(X)

    # classes_ order is determined by the classifier — typically alphabetical: A, D, H
    proba = model.predict_proba(X_transformed)   # shape (n, 3)
    classes = list(model.classes_)               # e.g. ['A', 'D', 'H']

    idx_h = classes.index("H")
    idx_d = classes.index("D")
    idx_a = classes.index("A")

    prob_h = proba[:, idx_h]
    prob_d = proba[:, idx_d]
    prob_a = proba[:, idx_a]

    predicted_result = model.predict(X_transformed).tolist()

    return {
        "home_team":        list(row_df["HomeTeam"]),
        "away_team":        list(row_df["AwayTeam"]),
        "prob_home":        prob_h,
        "prob_draw":        prob_d,
        "prob_away":        prob_a,
        "predicted_result": predicted_result,
    }


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def _bar(prob: float, width: int = 20) -> str:
    """Return a simple ASCII probability bar."""
    filled = round(prob * width)
    return "[" + "#" * filled + "." * (width - filled) + f"] {prob:.1%}"


RESULT_LABEL = {"H": "Home win", "D": "Draw", "A": "Away win"}


def _print_fixture_prediction(
    row: pd.Series, result: dict, idx: int = 0
) -> None:
    """Print a formatted prediction card for a single fixture."""
    home = result["home_team"][idx]
    away = result["away_team"][idx]
    ph = result["prob_home"][idx]
    pd_ = result["prob_draw"][idx]
    pa = result["prob_away"][idx]
    pred = result["predicted_result"][idx]
    actual = row.get("result", row.get("FTR", "?"))
    correct = "CORRECT" if pred == actual else "WRONG"

    print(f"\n  {'-' * 60}")
    print(f"  Season {int(row['Season'])}  |  {str(row['Date'])[:10]}")
    print(f"  {home}  vs  {away}")
    print(f"  {'-' * 60}")
    print(f"  Home win  {_bar(ph)}")
    print(f"  Draw      {_bar(pd_)}")
    print(f"  Away win  {_bar(pa)}")
    print(f"  {'-' * 60}")
    print(f"  Predicted : {RESULT_LABEL[pred]}")
    print(f"  Actual    : {RESULT_LABEL.get(actual, actual)}   {correct}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("\n" + "=" * 65)
    print(" Module 5 — Live Prediction Challenge")
    print("=" * 65)

    holdout_df = pd.read_csv(PROCESSED_DIR / "holdout.csv")
    print(f"\n  Hold-out set loaded : {len(holdout_df):,} matches")
    print(f"  Seasons             : {sorted(holdout_df['Season'].unique())}")

    # Sample 10 fixtures from the hold-out set
    sample = holdout_df.sample(n=min(10, len(holdout_df)), random_state=42).reset_index(drop=True)

    print("\n" + "-" * 65)
    print("  SAMPLE HOLD-OUT FIXTURE PREDICTIONS")
    print("-" * 65)

    for i, row in sample.iterrows():
        single = sample.iloc[[i]]
        result = predict_match(single)
        _print_fixture_prediction(row, result, idx=0)

    # Overall hold-out accuracy
    print("\n" + "-" * 65)
    print("  OVERALL HOLD-OUT ACCURACY")
    print("-" * 65)

    all_result = predict_match(holdout_df)
    pred_arr = np.array(all_result["predicted_result"])
    true_arr = holdout_df["result"].values
    holdout_acc = (pred_arr == true_arr).mean()

    # Training accuracy — re-derive from train+val combined
    from feature_engineering import fit_and_transform  # noqa: E402
    train_df = pd.read_csv(PROCESSED_DIR / "train.csv")
    val_df   = pd.read_csv(PROCESSED_DIR / "validation.csv")
    X_train, X_val, _, y_train, y_val, _, _ = fit_and_transform(
        train_df, val_df, holdout_df
    )
    model = joblib.load(MODELS_DIR / "random_forest.joblib")
    X_trainval = np.vstack([X_train, X_val])
    y_trainval = pd.concat([y_train, y_val], ignore_index=True)
    train_pred = model.predict(X_trainval)
    train_acc  = (train_pred == y_trainval.values).mean()
    gap = train_acc - holdout_acc

    print(f"\n  Training accuracy   (train+val) : {train_acc:.4f}  ({train_acc:.1%})")
    print(f"  Hold-out accuracy               : {holdout_acc:.4f}  ({holdout_acc:.1%})")
    print(f"  Generalisation gap              : {gap:+.4f}  ({gap:+.1%})")

    if gap <= 0.05:
        verdict = "Good — model generalises well; no significant overfitting detected."
    elif gap <= 0.10:
        verdict = "Moderate — some overfitting; consider reducing max_depth or n_estimators."
    else:
        verdict = "High — notable overfitting; model may not generalise to new seasons."
    print(f"\n  Verdict: {verdict}")
    print("\n" + "=" * 65)


if __name__ == "__main__":
    main()
