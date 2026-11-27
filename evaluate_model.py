"""Evaluation helpers shared by training and the Streamlit dashboard."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_model(model, features, labels) -> dict[str, object]:
    """Calculate classification metrics using Parkinson's group (1) as positive."""
    predictions = model.predict(features)
    unique_labels = np.unique(labels)

    roc_auc = None
    if len(unique_labels) == 2:
        if hasattr(model, "predict_proba"):
            positive_index = list(model.classes_).index(1)
            scores = model.predict_proba(features)[:, positive_index]
        elif hasattr(model, "decision_function"):
            scores = model.decision_function(features)
        else:
            scores = None

        if scores is not None:
            roc_auc = float(roc_auc_score(labels, scores))

    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, pos_label=1, zero_division=0)),
        "recall": float(recall_score(labels, predictions, pos_label=1, zero_division=0)),
        "f1_score": float(f1_score(labels, predictions, pos_label=1, zero_division=0)),
        "roc_auc": roc_auc,
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
    }
