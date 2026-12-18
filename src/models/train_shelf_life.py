
"""
FreshGuard AI
Phase 4 - Module 4.1
Shelf-Life Prediction Model Training

Models:
1. Linear Regression
2. Random Forest Regressor
3. Gradient Boosting Regressor

Evaluation:
- MAE
- RMSE
- R2 Score

The best model is selected using test RMSE.
"""

from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
)
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.services.model_metadata import model_metadata_service

DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "transformed"
    / "regression"
)

MODEL_DIR = PROJECT_ROOT / "models" / "regression"

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "model_evaluation"
)

TARGET_COLUMN = "remaining_shelf_life_days"

RANDOM_STATE = 42


def load_data():
    """Load transformed training and testing datasets."""

    train_path = DATA_DIR / "train_transformed.csv"
    test_path = DATA_DIR / "test_transformed.csv"

    if not train_path.exists():
        raise FileNotFoundError(train_path)

    if not test_path.exists():
        raise FileNotFoundError(test_path)

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    X_train = train_df.drop(columns=[TARGET_COLUMN])
    y_train = train_df[TARGET_COLUMN]

    X_test = test_df.drop(columns=[TARGET_COLUMN])
    y_test = test_df[TARGET_COLUMN]

    # Ensure the test feature order matches training.
    X_test = X_test.reindex(columns=X_train.columns)

    print("=" * 60)
    print("FRESHGUARD AI - SHELF-LIFE MODEL TRAINING")
    print("=" * 60)

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))
    print("Input features:", len(X_train.columns))

    return X_train, X_test, y_train, y_test


def create_models():
    """Create regression models."""

    models = {
        "Linear Regression": LinearRegression(),

        "Random Forest": RandomForestRegressor(
            n_estimators=300,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),

        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            random_state=RANDOM_STATE,
        ),
    }

    return models


def evaluate_model(model, X_test, y_test):
    """Evaluate a trained regression model."""

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(y_test, predictions)

    return predictions, mae, rmse, r2


def train_models(X_train, X_test, y_train, y_test):
    """Train and compare all regression models."""

    models = create_models()

    results = []
    trained_models = {}

    for model_name, model in models.items():

        print("\nTraining:", model_name)

        model.fit(X_train, y_train)

        predictions, mae, rmse, r2 = evaluate_model(
            model,
            X_test,
            y_test,
        )

        trained_models[model_name] = model

        results.append({
            "model": model_name,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
        })

        print("MAE:", round(mae, 4))
        print("RMSE:", round(rmse, 4))
        print("R2 Score:", round(r2, 4))

    return results, trained_models


def save_results(results, trained_models, X_test, y_test):
    """Save evaluation reports, predictions and best model."""

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="RMSE",
        ascending=True,
    )

    results_path = REPORT_DIR / "shelf_life_model_comparison.csv"

    results_df.to_csv(results_path, index=False)

    best_model_name = results_df.iloc[0]["model"]
    best_model = trained_models[best_model_name]

    best_model_path = MODEL_DIR / "best_shelf_life_model.joblib"

    joblib.dump(best_model, best_model_path)

    pipeline_path = (
        PROJECT_ROOT
        / "models"
        / "preprocessing"
        / "regression_pipeline_fitted.joblib"
    )
    best_result = results_df.iloc[0].to_dict()
    model_metadata_service.record_model(
        model_name="regression",
        display_name=best_model_name,
        model=best_model,
        artifact_path=best_model_path,
        dataset_path=DATA_DIR / "train_transformed.csv",
        pipeline=joblib.load(pipeline_path),
        pipeline_path=pipeline_path,
        training_configuration={
            "selection_metric": "RMSE",
            "selection_direction": "minimize",
            "candidate_models": list(trained_models),
            "selected_estimator_parameters": best_model.get_params(
                deep=False
            ),
        },
        metrics={
            key: value
            for key, value in best_result.items()
            if key != "model"
        },
        evaluation_report_path=results_path,
    )

    # Save predictions made by the selected model.
    best_predictions = best_model.predict(X_test)

    prediction_df = pd.DataFrame({
        "actual_remaining_shelf_life_days": y_test.to_numpy(),
        "predicted_remaining_shelf_life_days": best_predictions,
        "absolute_error_days": np.abs(
            y_test.to_numpy() - best_predictions
        ),
    })

    prediction_path = REPORT_DIR / "shelf_life_predictions.csv"

    prediction_df.to_csv(prediction_path, index=False)

    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)

    print(results_df.to_string(index=False))

    print("\nBEST MODEL:", best_model_name)
    print("Best model saved:", best_model_path)
    print("Comparison report:", results_path)
    print("Prediction report:", prediction_path)


def main():
    X_train, X_test, y_train, y_test = load_data()

    results, trained_models = train_models(
        X_train,
        X_test,
        y_train,
        y_test,
    )

    save_results(
        results,
        trained_models,
        X_test,
        y_test,
    )

    print("\n" + "=" * 60)
    print("MODULE 4.1 COMPLETED!")
    print("=" * 60)


if __name__ == "__main__":
    main()
