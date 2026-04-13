"""
Challenge Extension — Tier 1: Threshold Tuning
===============================================
Uses predict_proba to evaluate precision, recall, and F1 at thresholds
0.3, 0.4, 0.5, 0.6, 0.7 and plots the precision-recall vs threshold curve.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from sklearn.metrics import precision_score, recall_score, f1_score

from lab_regression import load_data, split_data, build_logistic_pipeline


def evaluate_thresholds(pipeline, X_test, y_test, thresholds=(0.3, 0.4, 0.5, 0.6, 0.7)):
    """Evaluate precision, recall, F1 at multiple probability thresholds.

    Args:
        pipeline: Fitted sklearn Pipeline with a classifier that supports predict_proba.
        X_test:   Test features.
        y_test:   True labels.
        thresholds: Iterable of threshold values to evaluate.

    Returns:
        DataFrame with columns threshold, precision, recall, f1.
    """
    probas = pipeline.predict_proba(X_test)[:, 1]  # P(churn=1)

    rows = []
    for t in thresholds:
        preds = (probas >= t).astype(int)
        rows.append(
            {
                "threshold": t,
                "precision": precision_score(y_test, preds, zero_division=0),
                "recall": recall_score(y_test, preds, zero_division=0),
                "f1": f1_score(y_test, preds, zero_division=0),
            }
        )

    return pd.DataFrame(rows)


def find_best_threshold(results_df):
    """Return the threshold row with the highest F1 score."""
    return results_df.loc[results_df["f1"].idxmax()]


def plot_threshold_curves(results_df, save_path="tier1_threshold_curves.png"):
    """Plot precision, recall, and F1 as a function of threshold."""
    fig, ax = plt.subplots(figsize=(8, 5))

    colors = {"precision": "#2196F3", "recall": "#F44336", "f1": "#4CAF50"}
    markers = {"precision": "o", "recall": "s", "f1": "D"}

    for metric, color in colors.items():
        ax.plot(
            results_df["threshold"],
            results_df[metric],
            marker=markers[metric],
            linewidth=2,
            markersize=8,
            color=color,
            label=metric.capitalize(),
        )
        # annotate each point
        for _, row in results_df.iterrows():
            ax.annotate(
                f"{row[metric]:.2f}",
                (row["threshold"], row[metric]),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=8,
                color=color,
            )

    best = find_best_threshold(results_df)
    ax.axvline(
        best["threshold"],
        color="#FF9800",
        linestyle="--",
        linewidth=1.8,
        label=f"Best F1 threshold = {best['threshold']}",
    )

    ax.set_xlabel("Classification Threshold", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title(
        "Precision / Recall / F1 vs Threshold\n(Petra Telecom Churn)", fontsize=13
    )
    ax.set_xticks(results_df["threshold"])
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    plt.close()
    print(f"Plot saved → {save_path}")


def explain_best_threshold(best_row, churn_rate=0.163):
    """Print a concise explanation of why the best threshold differs from 0.5."""
    t = best_row["threshold"]
    explanation = f"""
THRESHOLD ANALYSIS
==================
Best threshold by F1: {t}
  Precision : {best_row['precision']:.3f}
  Recall    : {best_row['recall']:.3f}
  F1        : {best_row['f1']:.3f}

Why does the best threshold differ from 0.5?
---------------------------------------------
The dataset is imbalanced: only {churn_rate*100:.1f}% of customers churn.
A logistic regression trained with class_weight="balanced" already shifts
its internal decision boundary to compensate, but the default output
threshold of 0.5 is still calibrated for a 50/50 class distribution.

With only ~16% positives, the model's predicted probabilities for churners
cluster below 0.5 — a probability of 0.35 may already be a strong churn
signal relative to the base rate.  Lowering the threshold captures more of
those true churners (higher recall) at the cost of more false alarms
(lower precision).

For churn prediction, missing a churner is typically more expensive than
an unnecessary retention call, so the optimal business threshold is almost
always below 0.5 on imbalanced data — reflected in the F1-maximizing
threshold found above.
"""
    print(explanation)


if __name__ == "__main__":
    df = load_data()
    numeric_features = [
        "tenure",
        "monthly_charges",
        "total_charges",
        "num_support_calls",
        "senior_citizen",
        "has_partner",
        "has_dependents",
    ]
    df_cls = df[numeric_features + ["churned"]].dropna()
    X_train, X_test, y_train, y_test = split_data(df_cls, "churned")

    pipe = build_logistic_pipeline()
    pipe.fit(X_train, y_train)

    thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]
    results = evaluate_thresholds(pipe, X_test, y_test, thresholds)

    print("\nThreshold evaluation results:")
    print(results.to_string(index=False, float_format="%.4f"))

    best = find_best_threshold(results)
    explain_best_threshold(best)
    plot_threshold_curves(results)
