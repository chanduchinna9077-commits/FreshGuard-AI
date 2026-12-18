
"""
FreshGuard AI
Module 3.6 - Train/Test Split

Creates reproducible train/test datasets for:
1. Shelf-life regression
2. Spoilage-risk classification
3. Anomaly detection
"""

from pathlib import Path

import pandas as pd

from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = (
    PROJECT_ROOT / "data" / "processed" / "task_datasets"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "data" / "processed" / "splits"
)

RANDOM_STATE = 42
TEST_SIZE = 0.20

TASKS = {
    "regression": {
        "target": "remaining_shelf_life_days",
        "stratify": False,
    },
    "classification": {
        "target": "spoilage_risk",
        "stratify": True,
    },
    "anomaly": {
        "target": "is_anomaly",
        "stratify": True,
    },
}


def load_task_dataset(task_name):
    """Load one prepared task dataset."""

    file_path = INPUT_DIR / f"{task_name}_dataset.csv"

    if not file_path.exists():
        raise FileNotFoundError(file_path)

    return pd.read_csv(file_path)


def split_task_dataset(task_name, config):
    """Split one task dataset into training and testing data."""

    df = load_task_dataset(task_name)

    target = config["target"]

    if target not in df.columns:
        raise ValueError(f"Target column not found: {target}")

    X = df.drop(columns=[target])
    y = df[target]

    stratify_values = y if config["stratify"] else None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=stratify_values,
    )

    task_output_dir = OUTPUT_DIR / task_name
    task_output_dir.mkdir(parents=True, exist_ok=True)

    train_df = X_train.copy()
    train_df[target] = y_train

    test_df = X_test.copy()
    test_df[target] = y_test

    train_path = task_output_dir / "train.csv"
    test_path = task_output_dir / "test.csv"

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    print(f"\n{task_name.upper()} SPLIT")
    print("-" * 45)
    print("Original records:", len(df))
    print("Training records:", len(train_df))
    print("Testing records:", len(test_df))
    print("Training percentage:", round(len(train_df) / len(df) * 100, 2))
    print("Testing percentage:", round(len(test_df) / len(df) * 100, 2))

    if config["stratify"]:
        print("\nOriginal target distribution:")
        print(y.value_counts(normalize=True).sort_index().round(4))

        print("\nTraining target distribution:")
        print(y_train.value_counts(normalize=True).sort_index().round(4))

        print("\nTesting target distribution:")
        print(y_test.value_counts(normalize=True).sort_index().round(4))

    print("\nSaved training data:", train_path)
    print("Saved testing data:", test_path)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("FRESHGUARD AI - TRAIN/TEST SPLIT")
    print("=" * 60)

    for task_name, config in TASKS.items():
        split_task_dataset(task_name, config)

    print("\n" + "=" * 60)
    print("ALL DATASETS SPLIT SUCCESSFULLY!")
    print("=" * 60)


if __name__ == "__main__":
    main()
