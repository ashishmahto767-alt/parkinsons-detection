"""Dataset loading and leakage-safe preprocessing helpers."""

from pathlib import Path
import re

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "parkinsons.data"
TARGET_COLUMN = "status"
GROUP_COLUMN = "name"
SUBJECT_PATTERN = re.compile(r"(?:^|_)(S\d+)(?:_|$)")


def load_dataset(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Load the dataset, remove exact duplicate rows, and validate its schema."""
    dataset = pd.read_csv(path)
    required_columns = {TARGET_COLUMN, GROUP_COLUMN}
    missing_columns = required_columns.difference(dataset.columns)
    if missing_columns:
        raise ValueError(
            "Dataset is missing required column(s): "
            + ", ".join(sorted(missing_columns))
        )

    dataset = dataset.drop_duplicates().reset_index(drop=True)
    if dataset[TARGET_COLUMN].isna().any():
        raise ValueError(f"The target column '{TARGET_COLUMN}' contains missing values.")
    if dataset[GROUP_COLUMN].isna().any():
        raise ValueError(f"The subject column '{GROUP_COLUMN}' contains missing values.")

    try:
        dataset[TARGET_COLUMN] = pd.to_numeric(dataset[TARGET_COLUMN], errors="raise").astype(int)
    except (TypeError, ValueError) as error:
        raise ValueError(f"The target column '{TARGET_COLUMN}' must contain integers.") from error

    target_values = set(dataset[TARGET_COLUMN].unique())
    if target_values != {0, 1}:
        raise ValueError(
            f"Expected binary labels 0 and 1 in '{TARGET_COLUMN}', found {target_values}."
        )

    return dataset


def get_feature_columns(dataset: pd.DataFrame) -> list[str]:
    """Return all numeric model features, excluding the subject ID and target."""
    features = [
        column
        for column in dataset.columns
        if column not in {GROUP_COLUMN, TARGET_COLUMN}
    ]
    non_numeric = [
        column
        for column in features
        if not pd.api.types.is_numeric_dtype(dataset[column])
    ]
    if non_numeric:
        raise ValueError(
            "Expected numeric voice features; non-numeric column(s): "
            + ", ".join(non_numeric)
        )
    if not features:
        raise ValueError("No numeric voice feature columns were found.")
    return features


def extract_subject_ids(names: pd.Series) -> pd.Series:
    """Extract subject IDs such as S01 from dataset recording identifiers."""
    subject_ids = names.astype("string").str.extract(
        r"(?:^|_)(S\d+)(?:_|$)", expand=False
    )
    if subject_ids.isna().any():
        examples = names[subject_ids.isna()].astype(str).head(3).tolist()
        raise ValueError(
            "Could not extract a subject ID from the 'name' column. "
            f"Example value(s): {examples}"
        )
    return subject_ids
