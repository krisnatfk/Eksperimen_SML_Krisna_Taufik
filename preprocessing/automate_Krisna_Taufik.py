"""
Automated preprocessing for the Breast Cancer Wisconsin Diagnostic Dataset.

Usage:
    python automate_Krisna_Taufik.py

Input:
    ../breast_cancer_raw/breast_cancer_raw.csv

Output:
    breast_cancer_preprocessing/train_preprocessed.csv
    breast_cancer_preprocessing/test_preprocessed.csv
    breast_cancer_preprocessing/full_preprocessed.csv
"""

from pathlib import Path

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split


RAW_PATH = Path(__file__).resolve().parents[1] / "breast_cancer_raw" / "breast_cancer_raw.csv"
OUTPUT_DIR = Path(__file__).resolve().parent / "breast_cancer_preprocessing"
TARGET_COLUMN = "diagnosis"
RANDOM_STATE = 42
TEST_SIZE = 0.2


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize column names to snake_case."""
    cleaned = df.copy()
    cleaned.columns = [
        col.strip()
        .lower()
        .replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
        .replace("-", "_")
        for col in cleaned.columns
    ]
    return cleaned


def preprocess_data(raw_path: str | Path = RAW_PATH, output_dir: str | Path = OUTPUT_DIR) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run the same preprocessing flow used in the experiment notebook."""
    raw_path = Path(raw_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(raw_path)
    df = clean_column_names(df)

    if "target" in df.columns and TARGET_COLUMN not in df.columns:
        df = df.rename(columns={"target": TARGET_COLUMN})

    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' was not found in {raw_path}")

    # Remove duplicate records.
    df = df.drop_duplicates().reset_index(drop=True)

    # Separate feature columns and target.
    feature_columns = [col for col in df.columns if col != TARGET_COLUMN]

    # Median imputation for numeric features.
    imputer = SimpleImputer(strategy="median")
    df[feature_columns] = imputer.fit_transform(df[feature_columns])

    # IQR clipping to reduce the impact of extreme values.
    for column in feature_columns:
        q1 = df[column].quantile(0.25)
        q3 = df[column].quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        df[column] = df[column].clip(lower_bound, upper_bound)

    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)

    train_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df[TARGET_COLUMN],
    )

    train_df.to_csv(output_dir / "train_preprocessed.csv", index=False)
    test_df.to_csv(output_dir / "test_preprocessed.csv", index=False)
    df.to_csv(output_dir / "full_preprocessed.csv", index=False)

    print("Preprocessing finished successfully.")
    print(f"Raw data       : {raw_path}")
    print(f"Output folder  : {output_dir}")
    print(f"Train shape    : {train_df.shape}")
    print(f"Test shape     : {test_df.shape}")

    return train_df, test_df, df


if __name__ == "__main__":
    preprocess_data()
