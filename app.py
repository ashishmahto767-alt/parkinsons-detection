"""Streamlit dashboard for an educational Parkinson's voice dataset project."""

import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from preprocessing import (
    DATA_PATH,
    PROJECT_ROOT,
    extract_subject_ids,
    get_feature_columns,
    load_dataset,
)


from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "best_model.pkl"
EVALUATION_PATH = BASE_DIR / "evaluation.json"
COMPARISON_PATH = BASE_DIR / "model_comparison.csv"
FEATURE_IMPORTANCE_PATH = BASE_DIR / "random_forest_feature_importance.csv"
)

st.set_page_config(
    page_title="Parkinson's Voice Research Dashboard",
    page_icon="🧪",
    layout="wide",
)

st.markdown(
    """
    <style>
    .main { background-color: #f5f8fc; }
    .hero {
        padding: 1.5rem 1.8rem;
        border-radius: 16px;
        color: #ffffff;
        background: linear-gradient(115deg, #123b62, #227c83);
        margin-bottom: 1rem;
    }
    .metric-card {
        background: #ffffff;
        border: 1px solid #e3eaf1;
        border-radius: 12px;
        padding: 1rem 1.1rem;
        box-shadow: 0 3px 12px rgba(20, 54, 80, 0.05);
    }
    .disclaimer {
        padding: 0.9rem 1rem;
        border-left: 5px solid #d88a16;
        border-radius: 8px;
        background: #fff7e8;
        color: #493511;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def get_dataset() -> pd.DataFrame:
    return load_dataset(DATA_PATH)


@st.cache_data
def get_evaluation() -> dict:
    with EVALUATION_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_resource
def get_model() -> dict:
    return joblib.load(MODEL_PATH)


def show_disclaimer() -> None:
    st.markdown(
        """
        <div class="disclaimer">
        <strong>Academic demonstration only:</strong> This application is not a
        medical diagnostic tool. Its output only describes how a trained model
        classifies a sample relative to this selected dataset. It cannot diagnose
        Parkinson's disease or replace advice from a qualified healthcare professional.
        </div>
        """,
        unsafe_allow_html=True,
    )


def show_metric_card(label: str, value: str) -> None:
    st.markdown(
        f'<div class="metric-card"><div>{label}</div>'
        f'<h2 style="margin:0.35rem 0 0">{value}</h2></div>',
        unsafe_allow_html=True,
    )


def overview_page(dataset: pd.DataFrame, evaluation: dict) -> None:
    st.markdown(
        """
        <div class="hero">
        <h1>Parkinson's Disease Detection Using Machine Learning</h1>
        <p>Explore voice measurements and group-wise model evaluation from the
        Oxford Parkinson's dataset.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    show_disclaimer()
    st.subheader("Project overview")
    st.write(
        "This student project compares three classification pipelines using "
        "biomedical voice measurements. Subject identifiers are used only to "
        "keep recordings from the same participant together during evaluation; "
        "they are excluded from model features."
    )

    counts = dataset["status"].value_counts().sort_index()
    first, second, third = st.columns(3)
    with first:
        show_metric_card("Dataset recordings", f"{len(dataset):,}")
    with second:
        show_metric_card("Numerical voice features", str(len(get_feature_columns(dataset))))
    with third:
        show_metric_card(
            "Distinct subjects",
            str(extract_subject_ids(dataset["name"]).nunique()),
        )

    st.subheader("Dataset information")
    st.write(
        f"Source: [UCI Machine Learning Repository — Parkinsons]("
        "https://archive.ics.uci.edu/dataset/174/parkinsons)"
    )
    st.write(
        "The local file contains voice recordings, numeric voice measurements, "
        "and the binary `status` label (1 = Parkinson's group, 0 = healthy control "
        "group in this dataset)."
    )
    st.write(f"Loaded dataset shape: **{dataset.shape[0]} rows × {dataset.shape[1]} columns**")
    st.write(
        f"Class counts: **status 1:** {int(counts.get(1, 0))} recordings; "
        f"**status 0:** {int(counts.get(0, 0))} recordings."
    )

    with st.expander("Inspect the dataset (first five rows, columns, and missing values)"):
        st.dataframe(dataset.head(), width="stretch")
        st.write("Columns:", list(dataset.columns))
        missing_values = dataset.isna().sum()
        st.write("Missing values by column:")
        st.dataframe(
            missing_values[missing_values > 0]
            .rename("missing_values")
            .to_frame(),
            width="stretch",
        )
        if missing_values.sum() == 0:
            st.success("No missing values were found in the loaded dataset.")

    st.subheader("Model comparison snapshot")
    comparison = pd.read_csv(COMPARISON_PATH, index_col="model")
    metric_columns = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    st.dataframe(
        comparison[metric_columns].style.format("{:.3f}", na_rep="N/A"),
        width="stretch",
    )
    st.caption(
        f"Selected model: **{evaluation['best_model']}**. Model selection uses "
        "held-out F1, with ROC-AUC and accuracy as tie-breakers."
    )


def evaluation_page(evaluation: dict) -> None:
    st.title("Model evaluation")
    st.write(
        "All three models use the same subject-wise held-out fold. The scores "
        "describe this small dataset split and are not evidence of clinical performance."
    )
    split = evaluation["split"]
    st.info(
        f"Split method: {split['method']} ({split['folds']} folds). "
        f"Training subjects: {split['train_subjects']}; test subjects: "
        f"{split['test_subjects']}; overlap: {split['overlapping_subjects']}."
    )

    comparison = pd.read_csv(COMPARISON_PATH, index_col="model")
    metric_columns = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    st.subheader("Metric comparison")
    st.dataframe(
        comparison[metric_columns].style.format("{:.3f}", na_rep="N/A"),
        width="stretch",
    )
    chart_data = comparison[["accuracy", "precision", "recall", "f1_score"]]
    st.bar_chart(chart_data, y_label="Score", height=330)

    selected_name = evaluation["best_model"]
    selected_metrics = evaluation["models"][selected_name]
    st.subheader(f"Confusion matrix — {selected_name}")
    matrix = np.asarray(selected_metrics["confusion_matrix"])
    figure, axis = plt.subplots(figsize=(5.5, 4))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Control (0)", "Parkinson's group (1)"],
        yticklabels=["Control (0)", "Parkinson's group (1)"],
        ax=axis,
    )
    axis.set_xlabel("Predicted group")
    axis.set_ylabel("Actual group")
    st.pyplot(figure, clear_figure=True)
    plt.close(figure)
    st.caption("Rows are actual labels; columns are model-predicted labels.")

    st.subheader("Random Forest feature importance")
    importances = pd.read_csv(FEATURE_IMPORTANCE_PATH).head(12).sort_values(
        "importance", ascending=True
    )
    figure, axis = plt.subplots(figsize=(9, 6))
    sns.barplot(
        data=importances,
        x="importance",
        y="feature",
        color="#267f88",
        ax=axis,
    )
    axis.set_title("Top 12 features used by the fitted Random Forest")
    axis.set_xlabel("Relative feature importance")
    axis.set_ylabel("Dataset feature")
    figure.tight_layout()
    st.pyplot(figure, clear_figure=True)
    plt.close(figure)
    st.caption(
        "Feature importance is a model-specific association, not proof that a "
        "feature causes or clinically identifies Parkinson's disease."
    )


def prediction_page(model_bundle: dict) -> None:
    st.title("Explore a sample prediction")
    st.write(
        "Enter the 22 numerical voice measurements from a sample. Do not enter "
        "personal, identifying, or medical-history information."
    )
    show_disclaimer()

    feature_columns = model_bundle["feature_columns"]
    entered_values: dict[str, float | None] = {}
    with st.form("voice_measurements_form"):
        st.caption("All fields are required. Values must be finite numbers.")
        columns = st.columns(2)
        for index, feature in enumerate(feature_columns):
            with columns[index % 2]:
                entered_values[feature] = st.number_input(
                    feature,
                    value=None,
                    placeholder="Enter a numeric value",
                    format="%.6f",
                    key=f"feature_{index}",
                )
        submitted = st.form_submit_button("Classify this sample", type="primary")

    if submitted:
        missing = [name for name, value in entered_values.items() if value is None]
        invalid = [
            name
            for name, value in entered_values.items()
            if value is not None and not np.isfinite(value)
        ]
        if missing or invalid:
            details = []
            if missing:
                details.append(f"Missing values: {', '.join(missing)}.")
            if invalid:
                details.append(f"Invalid numeric values: {', '.join(invalid)}.")
            st.error("Please check the form. " + " ".join(details))
            return

        sample = pd.DataFrame(
            [[entered_values[name] for name in feature_columns]],
            columns=feature_columns,
        )
        prediction = int(model_bundle["pipeline"].predict(sample)[0])
        if prediction == 1:
            st.warning(
                "Model output: this sample resembles the Parkinson's group "
                "in the selected dataset."
            )
        else:
            st.success(
                "Model output: this sample resembles the healthy control group "
                "in the selected dataset."
            )
        st.caption(
            "This is only a dataset-model classification, not a medical result "
            "or a diagnosis. Do not use it to make health decisions."
        )


def about_page() -> None:
    st.title("About this project")
    st.markdown(
        """
        **Dataset source:** [UCI Machine Learning Repository — Parkinsons](
        https://archive.ics.uci.edu/dataset/174/parkinsons)

        **Target:** `status` (1 = Parkinson's group and 0 = healthy control group
        in this dataset). The `name` column contains recording/subject IDs. Its
        extracted subject ID is used to form non-overlapping train and test
        groups, and the original ID is never passed to a classifier.

        **Limitations:** This dataset is small and contains repeated voice
        recordings from the same participants. Group-wise splitting reduces
        train/test leakage, but the resulting evaluation is still based on one
        fold and does not establish performance on other people, devices,
        populations, or clinical settings. Model scores and feature importance
        are educational summaries only.
        """
    )
    show_disclaimer()


def main() -> None:
    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Go to",
        ["Project overview", "Model evaluation", "Try a prediction", "About & limitations"],
    )

    if not MODEL_PATH.exists() or not EVALUATION_PATH.exists():
        st.title("Parkinson's Voice Research Dashboard")
        st.warning(
            "The trained model files are not available yet. From the project "
            "folder, run `python -m src.train_model`, then refresh this page."
        )
        show_disclaimer()
        return

    dataset = get_dataset()
    evaluation = get_evaluation()
    model_bundle = get_model()

    if page == "Project overview":
        overview_page(dataset, evaluation)
    elif page == "Model evaluation":
        evaluation_page(evaluation)
    elif page == "Try a prediction":
        prediction_page(model_bundle)
    else:
        about_page()

    st.sidebar.markdown("---")
    st.sidebar.caption("Academic demonstration — not for medical decisions.")


if __name__ == "__main__":
    main()
