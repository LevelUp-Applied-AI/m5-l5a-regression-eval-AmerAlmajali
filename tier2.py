"""
Challenge Extension — Tier 2: Config-Driven Model Sweep
========================================================
Reads models_config.yaml, instantiates each model inside a Pipeline,
runs stratified k-fold cross-validation, and prints a formatted results table.

Usage:
    python tier2_model_sweep.py
    python tier2_model_sweep.py --config my_other_config.yaml
"""

import argparse
import importlib
import yaml
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, StratifiedKFold, KFold

from lab_regression import load_data, split_data


# ---------------------------------------------------------------------------
# Core sweep function
# ---------------------------------------------------------------------------


def load_config(config_path: str) -> list[dict]:
    """Parse a YAML config file and return the list of model definitions."""
    with open(config_path, "r") as fh:
        cfg = yaml.safe_load(fh)
    return cfg["models"]


def instantiate_model(model_def: dict):
    """Dynamically instantiate a sklearn model from its config dict.

    Supports any model reachable via sklearn.linear_model, sklearn.ensemble,
    sklearn.svm, sklearn.tree, or sklearn.neighbors.

    Args:
        model_def: dict with keys 'type' and 'params'.

    Returns:
        Instantiated sklearn estimator.
    """
    search_modules = [
        "sklearn.linear_model",
        "sklearn.ensemble",
        "sklearn.svm",
        "sklearn.tree",
        "sklearn.neighbors",
    ]
    cls = None
    for module_name in search_modules:
        try:
            module = importlib.import_module(module_name)
            cls = getattr(module, model_def["type"], None)
            if cls is not None:
                break
        except ModuleNotFoundError:
            continue

    if cls is None:
        raise ValueError(
            f"Cannot find model class '{model_def['type']}' in sklearn modules."
        )

    return cls(**model_def.get("params", {}))


def build_pipeline(model_def: dict) -> tuple[Pipeline, str]:
    """Build a StandardScaler + model Pipeline.

    Returns:
        (pipeline, task) where task is 'classification' or 'regression'.
    """
    estimator = instantiate_model(model_def)
    task = model_def.get("task", "classification")
    step_name = "regressor" if task == "regression" else "classifier"

    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (step_name, estimator),
        ]
    )
    return pipe, task


def run_sweep(
    config_path: str,
    X_cls,
    y_cls,  # classification data
    X_reg,
    y_reg,  # regression data
    cv_folds: int = 5,
) -> pd.DataFrame:
    """Run cross-validation for every model in the config.

    Args:
        config_path: Path to YAML config file.
        X_cls, y_cls: Features/labels for classification models.
        X_reg, y_reg: Features/target for regression models.
        cv_folds: Number of CV folds.

    Returns:
        DataFrame with columns: name, task, scoring, mean_cv, std_cv, min_cv, max_cv.
    """
    model_defs = load_config(config_path)

    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    kf = KFold(n_splits=cv_folds, shuffle=True, random_state=42)

    rows = []
    for mdef in model_defs:
        pipe, task = build_pipeline(mdef)

        if task == "regression":
            scoring = "r2"
            scores = cross_val_score(pipe, X_reg, y_reg, cv=kf, scoring=scoring)
        else:
            scoring = "f1"
            scores = cross_val_score(pipe, X_cls, y_cls, cv=skf, scoring=scoring)

        rows.append(
            {
                "name": mdef["name"],
                "task": task,
                "scoring": scoring,
                "mean_cv": scores.mean(),
                "std_cv": scores.std(),
                "min_cv": scores.min(),
                "max_cv": scores.max(),
            }
        )
        print(
            f"   {mdef['name']:40s} {scoring}={scores.mean():.4f} ± {scores.std():.4f}"
        )

    return pd.DataFrame(rows)


def print_results_table(df: pd.DataFrame):
    """Print a formatted, sorted results table."""
    print("\n" + "=" * 80)
    print(f"  MODEL SWEEP RESULTS  ({len(df)} configurations)")
    print("=" * 80)

    for task in ["classification", "regression"]:
        subset = df[df["task"] == task].sort_values("mean_cv", ascending=False)
        if subset.empty:
            continue

        metric = subset["scoring"].iloc[0].upper()
        print(
            f"\n  {'CLASSIFICATION' if task == 'classification' else 'REGRESSION'} — scored by {metric}"
        )
        print(f"  {'Model':<40} {'Mean':>8} {'Std':>7} {'Min':>7} {'Max':>7}")
        print(f"  {'-'*40} {'-'*8} {'-'*7} {'-'*7} {'-'*7}")

        for _, row in subset.iterrows():
            print(
                f"  {row['name']:<40} "
                f"{row['mean_cv']:>8.4f} "
                f"{row['std_cv']:>7.4f} "
                f"{row['min_cv']:>7.4f} "
                f"{row['max_cv']:>7.4f}"
            )

    print("\n" + "=" * 80)

    best_cls = (
        df[df["task"] == "classification"]
        .sort_values("mean_cv", ascending=False)
        .iloc[0]
    )
    best_reg = (
        df[df["task"] == "regression"].sort_values("mean_cv", ascending=False).iloc[0]
    )
    print(f"\n  Best classifier : {best_cls['name']}  (F1={best_cls['mean_cv']:.4f})")
    print(f"  Best regressor  : {best_reg['name']}  (R²={best_reg['mean_cv']:.4f})")
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Config-driven sklearn model sweep.")
    parser.add_argument(
        "--config",
        default="models_config.yaml",
        help="Path to YAML config file (default: models_config.yaml)",
    )
    parser.add_argument("--folds", type=int, default=5, help="CV folds (default: 5)")
    args = parser.parse_args()

    # ── Load data ────────────────────────────────────────────────────────────
    df = load_data()

    cls_features = [
        "tenure",
        "monthly_charges",
        "total_charges",
        "num_support_calls",
        "senior_citizen",
        "has_partner",
        "has_dependents",
    ]
    reg_features = [
        "tenure",
        "total_charges",
        "num_support_calls",
        "senior_citizen",
        "has_partner",
        "has_dependents",
    ]

    df_cls = df[cls_features + ["churned"]].dropna()
    df_reg = df[reg_features + ["monthly_charges"]].dropna()

    X_cls_tr, _, y_cls_tr, _ = split_data(df_cls, "churned")
    X_reg_tr, _, y_reg_tr, _ = split_data(df_reg, "monthly_charges")

    # ── Run sweep ────────────────────────────────────────────────────────────
    print(f"\nRunning sweep from config: {args.config}\n")
    results = run_sweep(
        args.config,
        X_cls_tr,
        y_cls_tr,
        X_reg_tr,
        y_reg_tr,
        cv_folds=args.folds,
    )

    print_results_table(results)

    # Save to CSV for reference
    results.to_csv("tier2_sweep_results.csv", index=False)
    print("Results saved : tier2_sweep_results.csv")
