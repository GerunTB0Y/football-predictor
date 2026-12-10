"""
Module 3 — Model Training
==========================
Trains a Random Forest classifier on the engineered feature matrix for
three-class prediction (H = home win, D = draw, A = away win).

Steps
-----
1. Load the three cleaned CSV splits (output of Module 1).
2. Transform them with the preprocessing pipeline (Module 2) —
   fitted on training data only.
3. Train a baseline RandomForestClassifier (n_estimators=100, random_state=42).
4. Evaluate baseline on the validation set.
5. Run GridSearchCV over n_estimators and max_depth.
6. Re-train the best estimator on train + validation combined.
7. Serialise the final model to models/random_forest.joblib.
8. Print a full classification report and confusion matrix.

Usage:
    python src/train_model.py

Outputs:
    models/random_forest.joblib
    Console: validation metrics, grid-search results, final classification report
"""

import json
import sklearn
import pathlib
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import GridSearchCV

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = pathlib.Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"

sys.path.insert(0, str(ROOT / "src"))
from feature_engineering import (  # noqa: E402
    build_pipeline, fit_and_transform, get_feature_names, get_feature_target,
)

BACKTEST_SEASONS = 5   # how many recent seasons to replay for the average accuracy


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def _print_metrics(y_true, y_pred, label: str = "Validation") -> None:
    """Print accuracy for a split."""
    acc = accuracy_score(y_true, y_pred)
    print(f"\n  {label} metrics")
    print(f"    Accuracy : {acc:.4f}  ({acc:.1%})")


def _print_confusion(y_true, y_pred, classes: list[str], label: str = "Validation") -> None:
    """Print a labelled 3×3 confusion matrix."""
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    print(f"\n  {label} confusion matrix")
    header = "            " + "  ".join(f"Pred {c:<4}" for c in classes)
    print(f"  {header}")
    for i, actual_class in enumerate(classes):
        row_str = "  ".join(f"{cm[i, j]:>8}" for j in range(len(classes)))
        print(f"  Actual {actual_class:<4}  {row_str}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 65)
    print(" Module 3 — Model Training")
    print("=" * 65)

    # ------------------------------------------------------------------
    # 1. Load splits
    # ------------------------------------------------------------------
    train_df      = pd.read_csv(PROCESSED_DIR / "train.csv")
    validation_df = pd.read_csv(PROCESSED_DIR / "validation.csv")
    holdout_df    = pd.read_csv(PROCESSED_DIR / "holdout.csv")

    print(f"\n  Splits loaded:")
    print(f"    Train      : {len(train_df):,} rows")
    print(f"    Validation : {len(validation_df):,} rows")
    print(f"    Hold-out   : {len(holdout_df):,} rows")

    # ------------------------------------------------------------------
    # 2. Feature engineering
    # ------------------------------------------------------------------
    X_train, X_val, X_holdout, y_train, y_val, y_holdout, pipeline = fit_and_transform(
        train_df, validation_df, holdout_df
    )
    feature_names = get_feature_names()

    # Persist preprocessor
    joblib.dump(pipeline, MODELS_DIR / "preprocessor.joblib")
    joblib.dump(feature_names, MODELS_DIR / "feature_names.joblib")

    print(f"\n  Feature matrix shapes:")
    print(f"    Train      : {X_train.shape}")
    print(f"    Validation : {X_val.shape}")
    print(f"    Hold-out   : {X_holdout.shape}")

    classes = ["H", "D", "A"]  # home win, draw, away win

    # ------------------------------------------------------------------
    # 3. Baseline Random Forest
    # ------------------------------------------------------------------
    print("\n" + "-" * 65)
    print("  Step 1 — Baseline RandomForestClassifier (n_estimators=100)")
    print("-" * 65)

    baseline = RandomForestClassifier(
        n_estimators=100, random_state=42, n_jobs=-1
    )
    baseline.fit(X_train, y_train)

    y_pred_bl = baseline.predict(X_val)
    _print_metrics(y_val, y_pred_bl, label="Baseline — Validation")
    _print_confusion(y_val, y_pred_bl, classes, label="Baseline — Validation")

    # ------------------------------------------------------------------
    # 4. Grid search
    # ------------------------------------------------------------------
    print("\n" + "-" * 65)
    print("  Step 2 — GridSearchCV (n_estimators × max_depth)")
    print("-" * 65)

    param_grid = {
        "n_estimators":    [300, 500],
        "max_depth":       [4, 5, 8],
        "min_samples_leaf": [20, 40, 80],
    }

    grid_search = GridSearchCV(
        estimator=RandomForestClassifier(
            random_state=42, n_jobs=-1
        ),
        param_grid=param_grid,
        scoring="neg_log_loss",   # rewards honest probabilities, not forced class balance
        cv=3,
        n_jobs=-1,
        verbose=0,
        refit=True,
    )
    grid_search.fit(X_train, y_train)

    best_params   = grid_search.best_params_
    best_cv_score = grid_search.best_score_
    print(f"\n  Best params  : {best_params}")
    print(f"  Best CV log loss : {-best_cv_score:.4f}  (lower is better)")

    y_pred_gs = grid_search.best_estimator_.predict(X_val)
    _print_metrics(y_val, y_pred_gs, label="Grid-search best — Validation")

    # ------------------------------------------------------------------
    # 5. Re-train on train + validation combined
    # ------------------------------------------------------------------
    print("\n" + "-" * 65)
    print("  Step 3 — Re-train best model on Train + Validation combined")
    print("-" * 65)

    X_trainval = np.vstack([X_train, X_val])
    y_trainval = pd.concat([y_train, y_val], ignore_index=True)

    final_model = RandomForestClassifier(
        **best_params, random_state=42, n_jobs=-1
    )
    final_model.fit(X_trainval, y_trainval)

    y_pred_ho = final_model.predict(X_holdout)
    ho_acc = accuracy_score(y_holdout, y_pred_ho)
    home_pick_acc = float((y_holdout == "H").mean())
    print(f"\n  Hold-out accuracy (final model) : {ho_acc:.4f}  ({ho_acc:.1%})")
    print(f"  Baseline: always pick home win   : {home_pick_acc:.4f}  ({home_pick_acc:.1%})")

    # One season is a noisy test (some seasons have far more draws than others),
    # so also replay the last few seasons: train on everything before each one,
    # then test on it.
    all_df = pd.concat([train_df, validation_df, holdout_df], ignore_index=True)
    backtest_seasons = sorted(all_df["Season"].unique())[-BACKTEST_SEASONS:]
    bt_acc, bt_base = [], []
    for season in backtest_seasons:
        past, test = all_df[all_df["Season"] < season], all_df[all_df["Season"] == season]
        X_past, y_past = get_feature_target(past)
        X_test, y_test = get_feature_target(test)
        prep = build_pipeline()
        bt_model = RandomForestClassifier(**best_params, random_state=42, n_jobs=-1)
        bt_model.fit(prep.fit_transform(X_past), y_past)
        bt_acc.append(accuracy_score(y_test, bt_model.predict(prep.transform(X_test))))
        bt_base.append(float((y_test == "H").mean()))
    print(f"\n  Backtest over {len(backtest_seasons)} seasons ({backtest_seasons[0]}–{backtest_seasons[-1]}):")
    for season, acc, base in zip(backtest_seasons, bt_acc, bt_base):
        print(f"    {season}: model {acc:.1%}   always-home {base:.1%}")
    print(f"    Average: model {np.mean(bt_acc):.1%}   always-home {np.mean(bt_base):.1%}")

    # Saved so the web app can show how reliable the model is
    metrics = {
        "holdout_accuracy": round(float(ho_acc), 4),
        "home_pick_baseline": round(home_pick_acc, 4),
        "holdout_matches": int(len(y_holdout)),
        "holdout_season": int(holdout_df["Season"].iloc[0]),
        "backtest_accuracy": round(float(np.mean(bt_acc)), 4),
        "backtest_home_pick": round(float(np.mean(bt_base)), 4),
        "backtest_seasons": [int(s) for s in backtest_seasons],
        # The app needs this exact version to load the saved model
        "sklearn_version": sklearn.__version__,
    }
    (MODELS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # ------------------------------------------------------------------
    # 6. Classification report
    # ------------------------------------------------------------------
    print("\n" + "-" * 65)
    print("  Classification report — Hold-out set")
    print("-" * 65)
    print()
    print(classification_report(
        y_holdout, y_pred_ho,
        target_names=["Home win", "Draw", "Away win"],
        labels=classes,
        zero_division=0,
    ))
    _print_confusion(y_holdout, y_pred_ho, classes, label="Hold-out")

    # ------------------------------------------------------------------
    # 7. Generalisation gap
    # ------------------------------------------------------------------
    train_pred = final_model.predict(X_trainval)
    train_acc  = accuracy_score(y_trainval, train_pred)
    gap = train_acc - ho_acc

    print(f"\n  Training accuracy   (train+val) : {train_acc:.4f}  ({train_acc:.1%})")
    print(f"  Hold-out accuracy               : {ho_acc:.4f}  ({ho_acc:.1%})")
    print(f"  Generalisation gap              : {gap:+.4f}  ({gap:+.1%})")

    if gap <= 0.05:
        verdict = "Good — model generalises well; no significant overfitting detected."
    elif gap <= 0.10:
        verdict = "Moderate — some overfitting; consider reducing max_depth or n_estimators."
    else:
        verdict = "High — notable overfitting; model may not generalise to future seasons."
    print(f"\n  Verdict: {verdict}")

    # ------------------------------------------------------------------
    # 8. Save model
    # ------------------------------------------------------------------
    model_path = MODELS_DIR / "random_forest.joblib"
    joblib.dump(final_model, model_path)
    print(f"\n  Model saved  : {model_path}")
    print("\n" + "=" * 65)


if __name__ == "__main__":
    main()
