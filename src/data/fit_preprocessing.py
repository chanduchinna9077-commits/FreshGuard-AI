
"""
FreshGuard AI
Module 3.7 - Fit and Save Preprocessing Pipelines

Fits preprocessing transformers on training data only,
then transforms both training and testing data.
"""

from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]

SPLIT_DIR = PROJECT_ROOT / "data" / "processed" / "splits"

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "transformed"

PIPELINE_DIR = PROJECT_ROOT / "models" / "preprocessing"

TARGET_COLUMNS = {
    "regression": "remaining_shelf_life_days",
    "classification": "spoilage_risk",
    "anomaly": "is_anomaly",
}


def create_preprocessor(X):
    categorical_columns = X.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

    numerical_columns = [
        column for column in X.columns
        if column not in categorical_columns
    ]

    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    transformers = []

    if numerical_columns:
        transformers.append(
            ("numerical", numerical_pipeline, numerical_columns)
        )

    if categorical_columns:
        transformers.append(
            ("categorical", categorical_pipeline, categorical_columns)
        )

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )

    return preprocessor


def process_task(task_name, target):
    print(f"\nPROCESSING: {task_name.upper()}")
    print("-" * 50)

    task_split_dir = SPLIT_DIR / task_name

    train_df = pd.read_csv(task_split_dir / "train.csv")
    test_df = pd.read_csv(task_split_dir / "test.csv")

    X_train = train_df.drop(columns=[target])
    y_train = train_df[target]

    X_test = test_df.drop(columns=[target])
    y_test = test_df[target]

    # Create and fit the pipeline using training data only.
    preprocessor = create_preprocessor(X_train)

    X_train_transformed = preprocessor.fit_transform(X_train)

    # Test data is transformed using training-fitted parameters.
    X_test_transformed = preprocessor.transform(X_test)

    feature_names = preprocessor.get_feature_names_out()

    train_output = pd.DataFrame(
        X_train_transformed,
        columns=feature_names,
    )

    test_output = pd.DataFrame(
        X_test_transformed,
        columns=feature_names,
    )

    train_output[target] = y_train.reset_index(drop=True)
    test_output[target] = y_test.reset_index(drop=True)

    output_task_dir = OUTPUT_DIR / task_name
    output_task_dir.mkdir(parents=True, exist_ok=True)

    train_output.to_csv(
        output_task_dir / "train_transformed.csv",
        index=False,
    )

    test_output.to_csv(
        output_task_dir / "test_transformed.csv",
        index=False,
    )

    pipeline_path = (
        PIPELINE_DIR / f"{task_name}_pipeline_fitted.joblib"
    )

    joblib.dump(preprocessor, pipeline_path)

    print("Training records:", len(train_output))
    print("Testing records:", len(test_output))
    print("Transformed features:", len(feature_names))
    print("Training shape:", train_output.shape)
    print("Testing shape:", test_output.shape)
    print("Missing training values:", train_output.isna().sum().sum())
    print("Missing testing values:", test_output.isna().sum().sum())
    print("Fitted pipeline saved:", pipeline_path)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PIPELINE_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("FRESHGUARD AI - FIT PREPROCESSING PIPELINES")
    print("=" * 60)

    for task_name, target in TARGET_COLUMNS.items():
        process_task(task_name, target)

    print("\n" + "=" * 60)
    print("ALL PREPROCESSING PIPELINES FITTED AND SAVED!")
    print("=" * 60)


if __name__ == "__main__":
    main()
