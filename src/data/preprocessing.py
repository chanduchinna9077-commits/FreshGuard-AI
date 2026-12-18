
"""
FreshGuard AI
Module 3.5 - Data Preprocessing Pipelines

Creates separate preprocessing pipelines for:
1. Remaining shelf-life regression
2. Spoilage-risk classification
3. Anomaly detection

Important:
- Pipelines are saved UNFITTED.
- They will be fitted only on training data in a later module.
- Target leakage features are excluded from each task.
"""

from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "freshguard_engineered.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "task_datasets"
)

PIPELINE_DIR = (
    PROJECT_ROOT
    / "models"
    / "preprocessing"
)


# Columns that must never be used as model inputs
COMMON_EXCLUDED = [
    "batch_id",
    "remaining_shelf_life_days",
    "spoilage_risk",
    "is_anomaly",
]


# Prevent target leakage for each task
TASK_EXCLUSIONS = {
    "regression": COMMON_EXCLUDED + [
        "shelf_life_remaining_ratio",
        "shelf_life_consumed_ratio",
    ],
    "classification": COMMON_EXCLUDED + [
        "shelf_life_remaining_ratio",
        "shelf_life_consumed_ratio",
    ],
    "anomaly": COMMON_EXCLUDED + [
        "shelf_life_remaining_ratio",
        "shelf_life_consumed_ratio",
    ],
}


TARGET_COLUMNS = {
    "regression": "remaining_shelf_life_days",
    "classification": "spoilage_risk",
    "anomaly": "is_anomaly",
}


def load_dataset():
    """Load the engineered dataset."""

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    print("=" * 60)
    print("FRESHGUARD AI - DATA PREPROCESSING")
    print("=" * 60)

    print("Dataset shape:", df.shape)

    return df


def create_preprocessor(X):
    """
    Create a preprocessing pipeline.

    Numeric:
    - Median imputation
    - Standard scaling

    Categorical:
    - Most frequent imputation
    - One-hot encoding
    """

    categorical_columns = X.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

    numerical_columns = [
        column
        for column in X.columns
        if column not in categorical_columns
    ]

    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent"),
            ),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore"),
            ),
        ]
    )

    transformers = []

    if numerical_columns:
        transformers.append(
            (
                "numerical",
                numerical_pipeline,
                numerical_columns,
            )
        )

    if categorical_columns:
        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                categorical_columns,
            )
        )

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )

    return preprocessor, numerical_columns, categorical_columns


def prepare_task_dataset(df, task_name):
    """Prepare features and target for one ML task."""

    target_column = TARGET_COLUMNS[task_name]

    if target_column not in df.columns:
        raise ValueError(
            f"Missing target column: {target_column}"
        )

    excluded_columns = TASK_EXCLUSIONS[task_name]

    X = df.drop(
        columns=excluded_columns,
        errors="ignore",
    )

    y = df[target_column].copy()

    if X.empty:
        raise ValueError(
            f"No input features available for {task_name}"
        )

    if y.isna().any():
        raise ValueError(
            f"Target column contains missing values: {target_column}"
        )

    preprocessor, numerical, categorical = create_preprocessor(X)

    # Save the task dataset without fitting the pipeline.
    task_data = X.copy()
    task_data[target_column] = y

    output_file = OUTPUT_DIR / f"{task_name}_dataset.csv"
    task_data.to_csv(output_file, index=False)

    # Save an unfitted preprocessing pipeline.
    pipeline_file = PIPELINE_DIR / f"{task_name}_pipeline.joblib"
    joblib.dump(preprocessor, pipeline_file)

    print(f"\n{task_name.upper()} PREPROCESSING")
    print("-" * 45)
    print("Target:", target_column)
    print("Input features:", len(X.columns))
    print("Numerical features:", len(numerical))
    print("Categorical features:", len(categorical))
    print("Records:", len(X))
    print("Dataset saved:", output_file)
    print("Pipeline saved:", pipeline_file)

    return {
        "task": task_name,
        "records": len(X),
        "features": len(X.columns),
        "numerical": len(numerical),
        "categorical": len(categorical),
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PIPELINE_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataset()

    results = []

    for task_name in TARGET_COLUMNS:
        result = prepare_task_dataset(df, task_name)
        results.append(result)

    print("\n" + "=" * 60)
    print("PREPROCESSING SUMMARY")
    print("=" * 60)

    for result in results:
        print(
            f"{result['task'].upper()}: "
            f"{result['records']} records | "
            f"{result['features']} features | "
            f"{result['numerical']} numerical | "
            f"{result['categorical']} categorical"
        )

    print("\nAll task datasets and pipelines saved.")
    print("Pipelines are unfitted to prevent data leakage.")
    print("\nMODULE 3.5 COMPLETED!")
    print("=" * 60)


if __name__ == "__main__":
    main()
