"""Train, compare, evaluate, and save group-wise voice classification models."""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.evaluate_model import evaluate_model
from src.preprocessing import (
    DATA_PATH,
    GROUP_COLUMN,
    PROJECT_ROOT,
    TARGET_COLUMN,
    extract_subject_ids,
    get_feature_columns,
    load_dataset,
)


MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "best_model.pkl"
EVALUATION_PATH = MODEL_DIR / "evaluation.json"
COMPARISON_PATH = MODEL_DIR / "model_comparison.csv"
FEATURE_IMPORTANCE_PATH = MODEL_DIR / "random_forest_feature_importance.csv"


def build_models() -> dict[str, Pipeline]:
    """Create comparable pipelines with preprocessing fitted only on train data."""
    return {
        "Logistic Regression": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
        "Support Vector Machine": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    SVC(
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=300,
                        class_weight="balanced_subsample",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def main() -> None:
    dataset = load_dataset(DATA_PATH)
    feature_columns = get_feature_columns(dataset)
    features = dataset[feature_columns]
    labels = dataset[TARGET_COLUMN]
    groups = extract_subject_ids(dataset[GROUP_COLUMN])

    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    train_indices, test_indices = next(splitter.split(features, labels, groups))
    train_groups = set(groups.iloc[train_indices])
    test_groups = set(groups.iloc[test_indices])
    if train_groups.intersection(test_groups):
        raise RuntimeError("Group leakage detected: a subject occurs in both data splits.")

    train_features = features.iloc[train_indices]
    test_features = features.iloc[test_indices]
    train_labels = labels.iloc[train_indices]
    test_labels = labels.iloc[test_indices]
    if test_labels.nunique() != 2 or train_labels.nunique() != 2:
        raise RuntimeError(
            "The group-wise split must include both target classes in train and test."
        )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    models = build_models()
    trained_models: dict[str, Pipeline] = {}
    all_metrics: dict[str, dict[str, object]] = {}

    print(f"Dataset: {dataset.shape[0]} rows, {dataset.shape[1]} columns")
    print(f"Model features: {len(feature_columns)} (excluding name and status)")
    print(
        "Group-wise split: "
        f"{len(train_indices)} train rows / {len(test_indices)} test rows; "
        f"{len(train_groups)} train subjects / {len(test_groups)} test subjects"
    )
    print(f"Overlapping subjects: {len(train_groups.intersection(test_groups))}")

    for model_name, model in models.items():
        model.fit(train_features, train_labels)
        metrics = evaluate_model(model, test_features, test_labels)
        trained_models[model_name] = model
        all_metrics[model_name] = metrics
        print(
            f"{model_name}: accuracy={metrics['accuracy']:.3f}, "
            f"precision={metrics['precision']:.3f}, "
            f"recall={metrics['recall']:.3f}, "
            f"F1={metrics['f1_score']:.3f}, "
            f"ROC-AUC={metrics['roc_auc']}"
        )

    best_model_name = max(
        all_metrics,
        key=lambda name: (
            all_metrics[name]["f1_score"],
            all_metrics[name]["roc_auc"] or 0.0,
            all_metrics[name]["accuracy"],
        ),
    )
    best_model = trained_models[best_model_name]

    comparison = pd.DataFrame.from_dict(all_metrics, orient="index")
    comparison.index.name = "model"
    comparison.to_csv(COMPARISON_PATH)

    random_forest = trained_models["Random Forest"].named_steps["classifier"]
    feature_importance = pd.DataFrame(
        {
            "feature": feature_columns,
            "importance": random_forest.feature_importances_,
        }
    ).sort_values("importance", ascending=False)
    feature_importance.to_csv(FEATURE_IMPORTANCE_PATH, index=False)

    evaluation_summary = {
        "dataset": {
            "file": str(Path("data") / DATA_PATH.name),
            "rows_after_duplicate_removal": int(len(dataset)),
            "feature_count": len(feature_columns),
            "target_column": TARGET_COLUMN,
            "group_column": GROUP_COLUMN,
        },
        "split": {
            "method": "StratifiedGroupKFold",
            "folds": 5,
            "selected_fold": 1,
            "train_rows": len(train_indices),
            "test_rows": len(test_indices),
            "train_subjects": len(train_groups),
            "test_subjects": len(test_groups),
            "overlapping_subjects": len(train_groups.intersection(test_groups)),
        },
        "positive_class": "Parkinson's group in the selected dataset (status=1)",
        "selection_rule": "Highest F1; ties use ROC-AUC, then accuracy.",
        "best_model": best_model_name,
        "models": all_metrics,
    }
    with EVALUATION_PATH.open("w", encoding="utf-8") as file:
        json.dump(evaluation_summary, file, indent=2, allow_nan=False)

    joblib.dump(
        {
            "model_name": best_model_name,
            "pipeline": best_model,
            "feature_columns": feature_columns,
        },
        MODEL_PATH,
    )

    print(f"\nSelected model (by held-out F1): {best_model_name}")
    print(f"Saved trained pipeline: {MODEL_PATH}")
    print(f"Saved evaluation details: {EVALUATION_PATH}")
    print(f"Saved model comparison: {COMPARISON_PATH}")
    print(f"Saved Random Forest importances: {FEATURE_IMPORTANCE_PATH}")


if __name__ == "__main__":
    main()
