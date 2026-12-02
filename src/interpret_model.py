"""
Module 4 — Model Interpretation
================================
Analyses which features drive the trained Random Forest's predictions
using two complementary techniques:

  1. **Built-in Gini importance** (``model.feature_importances_``)
     — fast, but can over-weight continuous or high-cardinality features.

  2. **Permutation importance** (``sklearn.inspection.permutation_importance``)
     — model-agnostic; measures the drop in accuracy when each feature's
       values are randomly shuffled on the *validation* set.

Outputs
-------
  models/feature_importance.png  — side-by-side horizontal bar charts
  Console                        — ranked comparison table with disagreement flags

Usage:
    python src/interpret_model.py
"""

import pathlib
import sys

import joblib
import matplotlib
matplotlib.use("Agg")           # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = pathlib.Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR    = ROOT / "models"

sys.path.insert(0, str(ROOT / "src"))
from feature_engineering import fit_and_transform, get_feature_names  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _rank_array(values: np.ndarray) -> np.ndarray:
    """Return 1-based ranks sorted descending (most important = rank 1)."""
    order = np.argsort(values)[::-1]
    ranks = np.empty(len(values), dtype=int)
    ranks[order] = np.arange(1, len(values) + 1)
    return ranks


def build_importance_df(
    feature_names: list[str],
    gini_importances: np.ndarray,
    perm_importances: np.ndarray,
    perm_stds: np.ndarray,
) -> pd.DataFrame:
    """Assemble a comparison DataFrame.

    Columns
    -------
    feature   : feature name
    gini      : Gini importance (mean decrease in impurity)
    gini_rank : rank by Gini (1 = most important)
    perm_mean : permutation importance mean
    perm_std  : permutation importance std across repeats
    perm_rank : rank by permutation importance (1 = most important)
    rank_diff : abs(gini_rank − perm_rank)
    """
    gini_ranks = _rank_array(gini_importances)
    perm_ranks = _rank_array(perm_importances)

    df = pd.DataFrame({
        "feature":   feature_names,
        "gini":      gini_importances,
        "gini_rank": gini_ranks,
        "perm_mean": perm_importances,
        "perm_std":  perm_stds,
        "perm_rank": perm_ranks,
        "rank_diff": np.abs(gini_ranks - perm_ranks),
    })
    return df.sort_values("gini_rank").reset_index(drop=True)


def plot_importance(df: pd.DataFrame, save_path: pathlib.Path) -> None:
    """Create a side-by-side horizontal bar chart and save to *save_path*."""
    n = len(df)
    # Dark colours to match the web app's theme
    panel, text, muted, grid = "#111a2e", "#e7edf7", "#94a3b8", "#24324d"
    plt.rcParams.update({
        "text.color": text, "axes.labelcolor": muted, "xtick.color": muted, "ytick.color": text,
        "axes.edgecolor": grid, "axes.titlecolor": text,
    })
    fig, axes = plt.subplots(1, 2, figsize=(14, max(5, n * 0.52)), facecolor=panel)
    for ax in axes:
        ax.set_facecolor(panel)
        ax.grid(axis="x", color=grid, linewidth=0.6)
        ax.set_axisbelow(True)
    fig.suptitle(
        "Random Forest — Feature Importance Comparison\n"
        "Premier League Outcome Prediction (H / D / A)",
        fontsize=13, fontweight="bold", y=1.02,
    )

    # --- Left: Gini importance ---
    gini_df = df.sort_values("gini", ascending=True)
    axes[0].barh(
        gini_df["feature"], gini_df["gini"],
        color="#22c55e", edgecolor=panel, linewidth=0.5,
    )
    axes[0].set_title("Gini Importance\n(Mean Decrease in Impurity)", fontsize=11)
    axes[0].set_xlabel("Importance score")
    axes[0].tick_params(axis="y", labelsize=9)
    axes[0].spines[["top", "right"]].set_visible(False)

    # --- Right: Permutation importance ---
    perm_df = df.sort_values("perm_mean", ascending=True)
    axes[1].barh(
        perm_df["feature"], perm_df["perm_mean"],
        xerr=perm_df["perm_std"].values,
        color="#38bdf8", edgecolor=panel, linewidth=0.5,
        error_kw={"elinewidth": 1, "ecolor": muted, "capsize": 2},
    )
    axes[1].set_title("Permutation Importance\n(Mean Accuracy Drop on Validation)", fontsize=11)
    axes[1].set_xlabel("Mean accuracy decrease")
    axes[1].tick_params(axis="y", labelsize=9)
    axes[1].spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=panel)
    plt.close(fig)


def print_comparison_table(df: pd.DataFrame) -> None:
    """Print a formatted comparison table with disagreement flags."""
    DISAGREE_THRESHOLD = 2

    header = (
        f"{'#':>3}  {'Feature':<30}  {'Gini':>8}  {'GRank':>5}  "
        f"{'Perm':>8}  {'PRank':>5}  {'|dRank|':>7}  {'Note'}"
    )
    sep = "-" * len(header)
    print(f"\n{sep}\n{header}\n{sep}")

    for _, row in df.iterrows():
        note = "* DISAGREE" if row["rank_diff"] > DISAGREE_THRESHOLD else ""
        print(
            f"{row['gini_rank']:>3}  "
            f"{row['feature']:<30}  "
            f"{row['gini']:>8.5f}  "
            f"{int(row['gini_rank']):>5}  "
            f"{row['perm_mean']:>8.5f}  "
            f"{int(row['perm_rank']):>5}  "
            f"{int(row['rank_diff']):>7}  "
            f"{note}"
        )
    print(sep)

    disagreements = df[df["rank_diff"] > DISAGREE_THRESHOLD]
    print()
    if disagreements.empty:
        print("  [OK] Both methods broadly agree on feature rankings.")
    else:
        print(
            f"  [!] {len(disagreements)} feature(s) show notable ranking "
            f"disagreements (|dRank| > {DISAGREE_THRESHOLD}):"
        )
        for _, row in disagreements.iterrows():
            direction = (
                "higher by Gini" if row["gini_rank"] < row["perm_rank"]
                else "higher by Permutation"
            )
            print(
                f"      - {row['feature']}: Gini rank {int(row['gini_rank'])}, "
                f"Perm rank {int(row['perm_rank'])} -> {direction}"
            )

    print()
    print("  Interpretation notes:")
    print("    - Gini importance: how often a feature creates a split, weighted by")
    print("      impurity reduction. Can over-weight continuous features.")
    print("    - Permutation importance: actual drop in validation accuracy when the")
    print("      feature's signal is destroyed by shuffling. More reliable ranking.")
    print("    - Where both methods agree, confidence in that feature's importance is high.")
    print("    - Where they disagree, prefer the permutation importance.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 65)
    print(" Module 4 — Model Interpretation")
    print("=" * 65)

    model         = joblib.load(MODELS_DIR / "random_forest.joblib")
    feature_names = joblib.load(MODELS_DIR / "feature_names.joblib")

    print(f"\n  Model loaded        : {MODELS_DIR / 'random_forest.joblib'}")
    print(f"  Number of features  : {len(feature_names)}")

    # Rebuild validation feature matrix
    train_df      = pd.read_csv(PROCESSED_DIR / "train.csv")
    validation_df = pd.read_csv(PROCESSED_DIR / "validation.csv")
    holdout_df    = pd.read_csv(PROCESSED_DIR / "holdout.csv")

    _, X_val, _, _, y_val, _, _ = fit_and_transform(train_df, validation_df, holdout_df)
    print(f"\n  Validation set      : {X_val.shape[0]:,} rows × {X_val.shape[1]} features")

    # Gini importance
    gini_importances = model.feature_importances_

    # Permutation importance
    print("\n  Computing permutation importance (n_repeats=10) ...")
    perm_result = permutation_importance(
        model, X_val, y_val,
        n_repeats=10,
        random_state=42,
        n_jobs=-1,
        scoring="accuracy",
    )
    perm_means = perm_result.importances_mean
    perm_stds  = perm_result.importances_std

    # Build and display comparison
    importance_df = build_importance_df(feature_names, gini_importances, perm_means, perm_stds)
    print_comparison_table(importance_df)

    # Save chart
    chart_path = MODELS_DIR / "feature_importance.png"
    plot_importance(importance_df, chart_path)
    print(f"\n  Chart saved         : {chart_path}")
    print("\n" + "=" * 65)


if __name__ == "__main__":
    main()
