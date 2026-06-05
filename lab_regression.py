"""
Module 5 Week A — Lab: Regression & Evaluation

Build and evaluate logistic and linear regression models on the
Petra Telecom customer churn dataset.

Run: python lab_regression.py
"""

import matplotlib.pyplot as plt
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression, Ridge, Lasso
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    r2_score,
    ConfusionMatrixDisplay,
)


def load_data(filepath="data/telecom_churn.csv"):
    """Load the telecom churn dataset.

    Returns:
        DataFrame with all columns.
    """
    possible_paths = [
        filepath,
        os.path.join("starter", filepath),
        os.path.join("starter", "data", "telecom_churn.csv"),
        os.path.join("data", "telecom_churn.csv"),
    ]
    for path in possible_paths:
        if os.path.exists(path):
            filepath = path
            break
    df = pd.read_csv(filepath)
    print(f"Shape: {df.shape}")
    print(f"\nMissing values:\n{df.isnull().sum()}")
    if "churned" in df.columns:
        print(
            f"\nChurn distribution:\n{df['churned'].value_counts(normalize=True).round(3)}"
        )
    return df
    # TODO: Load the CSV and return the DataFrame


def split_data(df, target_col, test_size=0.2, random_state=42):
    """Split data into train and test sets with stratification.

    Args:
        df: DataFrame with features and target.
        target_col: Name of the target column.
        test_size: Fraction for test set.
        random_state: Random seed.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test).
    """

    X = df.drop(columns=target_col)
    y = df[target_col]

    if y.nunique() < 3:
        stratify = y
    else:
        stratify = None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )
    if stratify is not None:
        print(f"  Train churn rate: {y_train.mean():.3f}")
        print(f"  Test  churn rate: {y_test.mean():.3f}")
    return (X_train, X_test, y_train, y_test)
    # TODO: Separate features and target, then split with stratification


def build_logistic_pipeline():
    """Build a Pipeline with StandardScaler and LogisticRegression.

    Returns:
        sklearn Pipeline object.
    """

    pipe = Pipeline(
        [
            # ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    # C=1,
                    # penalty="elasticnet", solver="saga",
                    random_state=42,
                    max_iter=1000,
                    class_weight="balanced",
                ),
            ),
        ]
    )

    return pipe
    # TODO: Create and return a Pipeline with two steps


def build_ridge_pipeline():
    """Build a Pipeline with StandardScaler and Ridge regression.

    Returns:
        sklearn Pipeline object.
    """
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("regressor", Ridge(alpha=1.0, random_state=42)),
        ]
    )
    # TODO: Create and return a Pipeline for Ridge regression
    return pipe


def build_lasso_pipeline():
    """Build a Pipeline with StandardScaler and lasso regression.

    Returns:
        sklearn Pipeline object.
    """
    pipe = Pipeline(
        [("scaler", StandardScaler()), ("regressor", Lasso(alpha=0.1, random_state=42))]
    )
    return pipe


def evaluate_classifier(pipeline, X_train, X_test, y_train, y_test):
    """Train the pipeline and return classification metrics.

    Args:
        pipeline: sklearn Pipeline with a classifier.
        X_train, X_test: Feature arrays.
        y_train, y_test: Label arrays.

    Returns:
        Dictionary with keys: 'accuracy', 'precision', 'recall', 'f1'.
    """
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    ConfusionMatrixDisplay.from_predictions(y_test, predictions)
    plt.title("Confusion Matrix — Logistic Regression")
    plt.tight_layout()
    plt.savefig("ConfusionMatrix.png")
    plt.show()
    plt.close()
    print("Classification Report:\n")
    print(classification_report(y_test, predictions))
    report = classification_report(y_test, predictions, output_dict=True)

    results = {
        "accuracy": report["accuracy"],
        "precision": report["1"]["precision"],
        "recall": report["1"]["recall"],
        "f1": report["1"]["f1-score"],
    }
    return results
    # TODO: Fit the pipeline on training data, predict on test, compute metrics
    pass


def evaluate_regressor(pipeline, X_train, X_test, y_train, y_test):
    """Train the pipeline and return regression metrics.

    Args:
        pipeline: sklearn Pipeline with a regressor.
        X_train, X_test: Feature arrays.
        y_train, y_test: Target arrays.

    Returns:
        Dictionary with keys: 'mae', 'r2'.
    """
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    return {"mae": mae, "r2": r2}
    # TODO: Fit the pipeline, predict, and compute MAE and R²


def run_cross_validation(pipeline, X_train, y_train, cv=5):
    """Run stratified cross-validation on the pipeline.

    Args:
        pipeline: sklearn Pipeline.
        X_train: Training features.
        y_train: Training labels.
        cv: Number of folds.

    Returns:
        Array of cross-validation scores.
    """

    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    scores = cross_val_score(pipeline, X_train, y_train, cv=skf)
    print(f"\nCross-Validation scores per fold: {np.round(scores, 3)}")

    return scores

    # TODO: Run cross_val_score with StratifiedKFold


def compare_coefficients(ridge_pipe, lasso_pipe, feature_names):
    """Task 5: Print Ridge vs Lasso coefficients side by side.

    Features Lasso drives to zero are likely uninformative for predicting
    monthly_charges — their variance is not predictive once correlated
    features are already in the model (Lasso's L1 penalty forces redundant
    weights to exactly zero, unlike Ridge's L2 which merely shrinks them).
    """
    ridge_coefs = ridge_pipe.named_steps["regressor"].coef_
    lasso_coefs = lasso_pipe.named_steps["regressor"].coef_

    print(f"\n{'Feature':<22} {'Ridge':>10} {'Lasso':>10}  Lasso→0?")
    print("-" * 50)
    for name, r, l in zip(feature_names, ridge_coefs, lasso_coefs):
        zeroed = "   zeroed" if abs(l) < 1e-6 else ""
        print(f"{name:<22} {r:>10.4f} {l:>10.4f}{zeroed}")


if __name__ == "__main__":
    df = load_data()
    if df is not None:
        print(f"Loaded {len(df)} rows, {df.shape[1]} columns")

        # Select numeric features for classification
        numeric_features = [
            "tenure",
            "monthly_charges",
            "total_charges",
            "num_support_calls",
            "senior_citizen",
            "has_partner",
            "has_dependents",
        ]

        # Classification: predict churn
        df_cls = df[numeric_features + ["churned"]].dropna()
        split = split_data(df_cls, "churned")
        if split:
            X_train, X_test, y_train, y_test = split
            pipe = build_logistic_pipeline()
            if pipe:
                metrics = evaluate_classifier(pipe, X_train, X_test, y_train, y_test)
                print(f"Logistic Regression: {metrics}")

                scores = run_cross_validation(pipe, X_train, y_train)
                if scores is not None:
                    print(f"CV: {scores.mean():.3f} +/- {scores.std():.3f}")

        # Regression: predict monthly_charges
        df_reg = df[
            [
                "tenure",
                "total_charges",
                "num_support_calls",
                "senior_citizen",
                "has_partner",
                "has_dependents",
                "monthly_charges",
            ]
        ].dropna()
        split_reg = split_data(df_reg, "monthly_charges")
        split_lasso = split_data(df_reg, "monthly_charges")
        if split_reg:
            X_tr, X_te, y_tr, y_te = split_reg
            ridge_pipe = build_ridge_pipeline()
            if ridge_pipe:
                reg_metrics = evaluate_regressor(ridge_pipe, X_tr, X_te, y_tr, y_te)
                print(f"Ridge Regression: {reg_metrics}")
        if split_lasso:
            X_tr, X_te, y_tr, y_te = split_lasso
            lasso_pipe = build_lasso_pipeline()
            if lasso_pipe:
                lasso_metrics = evaluate_regressor(lasso_pipe, X_tr, X_te, y_tr, y_te)
                print(f"lasso Regression: {lasso_metrics}")
    regression_features = [
        "tenure",
        "total_charges",
        "num_support_calls",
        "senior_citizen",
        "has_partner",
        "has_dependents",
    ]
    compare_coefficients(ridge_pipe, lasso_pipe, regression_features)
# =============================================================================
# TASK 7: SUMMARY OF FINDINGS
# =============================================================================
"""
DATASET
-------
1,500 customers, 13 columns, no missing values.
Churn rate: 16.3% — a moderately imbalanced binary target.

1. MOST IMPORTANT FEATURES FOR PREDICTING CHURN
------------------------------------------------
Based on domain reasoning and the regression coefficients as a proxy:
- tenure: Longer-tenured customers are far less likely to churn. It is the
  strongest stabilizing signal in the dataset.
- monthly_charges: Higher bills increase churn risk. Customers sensitive to
  price are the most likely to leave.
- num_support_calls: More support calls signal dissatisfaction and are a
  leading indicator of departure.
- has_partner / has_dependents: Customers with family ties show slightly
  lower churn, likely due to higher switching costs.
- senior_citizen: Minor positive signal; seniors churn slightly more,
  possibly due to service complexity.

2. LOGISTIC REGRESSION PERFORMANCE
------------------------------------
Accuracy:  63%  — misleading on imbalanced data; a dummy "predict-all-0"
                   classifier would score 83.7%, so 63% is actually worse
                   than the naive baseline on raw accuracy alone.
Precision: 22.5% — of customers flagged as churners, only 1 in 4 actually churns.
Recall:    51.0% — the model catches about half of all true churners.
F1:        31.3%
CV accuracy: 60.7% ± 1.9% — consistent across folds, so no overfitting.

RECALL is more critical here. Missing a churner (false negative) means
losing a customer and their lifetime revenue with no chance to intervene.
A false alarm (false positive) only wastes a small retention offer budget.
The model's recall of ~51% is a starting point but leaves half of churners
undetected — a clear target for improvement.

3. RIDGE vs LASSO REGRESSION (predicting monthly_charges)
----------------------------------------------------------
Both models perform similarly: R² ≈ 0.715, MAE ≈ $10.59.
The dominant drivers are total_charges (+35) and tenure (-26), which are
strongly correlated with monthly spend by construction.
Lasso did NOT zero out any feature at alpha=0.1 — all six features retain
non-zero coefficients, meaning each contributes at least marginal signal.
At a higher alpha, Lasso would likely zero out has_dependents first (smallest
coefficient: 0.18), as it is the weakest predictor of monthly charges.

4. RECOMMENDED NEXT STEPS
--------------------------
a. Threshold tuning: lower the classification threshold below 0.5 using
   predict_proba to boost recall at an acceptable precision cost.
b. Add a DummyClassifier baseline (Thursday's Integration Task) to properly
   benchmark the model — raw accuracy is not meaningful here.
c. Include categorical features (contract type, payment method, internet
   service type) currently excluded from the numeric-only feature set.
d. Try a gradient-boosted model (XGBoost/LightGBM) and compare CV F1
   against the logistic baseline to quantify the gain from non-linearity.
e. Consider SMOTE oversampling or further adjusting class_weight to push
   recall higher if the business cost of false negatives is confirmed to
   outweigh false positives.
"""
