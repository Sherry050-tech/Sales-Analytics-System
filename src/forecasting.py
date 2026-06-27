"""
forecasting.py -- Machine Learning Forecasting Module (Module 7).

Implements a complete ML pipeline for sales forecasting:
feature engineering, model training (Linear Regression + Random Forest),
evaluation (MAE, RMSE, R2), model comparison, persistence, and
user-facing prediction.
"""

import os
import pickle

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from src.utils import (
    MODEL_PATH, ensure_directories, currency, header, sub_header, print_table
)


class SalesForecaster:
    """
    Machine learning pipeline for forecasting sales.

    Trains and compares Linear Regression and Random Forest models,
    selects the best performer, and provides prediction capabilities.
    """

    _CATEGORICAL_COLS = ["Category", "Sub-Category", "Region", "Segment", "Ship Mode"]

    def __init__(self, df: pd.DataFrame) -> None:
        """
        Initialize the forecaster.

        Args:
            df: Cleaned DataFrame with all expected columns.
        """
        self._df = df.copy()
        self._encoders: dict[str, LabelEncoder] = {}
        self._features: list[str] = []
        self._best_model = None
        self._best_model_name: str = ""
        self._metrics: dict[str, dict[str, float]] = {}
        self._is_trained: bool = False

        if "Order Date" in self._df.columns:
            self._df["Order Date"] = pd.to_datetime(
                self._df["Order Date"], errors="coerce"
            )

    @property
    def is_trained(self) -> bool:
        """Whether the model has been trained."""
        return self._is_trained

    # ========================================================================
    #  Feature Engineering
    # ========================================================================

    def _engineer_features(self) -> pd.DataFrame:
        """
        Create features from the dataset for ML training.

        Returns:
            DataFrame with engineered features and target (Sales).
        """
        df = self._df.copy()

        # Temporal features from Order Date
        df["Year"] = df["Order Date"].dt.year
        df["Month"] = df["Order Date"].dt.month
        df["DayOfWeek"] = df["Order Date"].dt.dayofweek
        df["Quarter"] = df["Order Date"].dt.quarter
        df["DayOfYear"] = df["Order Date"].dt.dayofyear
        df["WeekOfYear"] = df["Order Date"].dt.isocalendar().week.astype(int)

        # Encode categorical columns
        for col in self._CATEGORICAL_COLS:
            if col in df.columns:
                le = LabelEncoder()
                df[f"{col}_Encoded"] = le.fit_transform(df[col].astype(str))
                self._encoders[col] = le

        # Define feature columns
        self._features = [
            "Quantity", "Discount",
            "Year", "Month", "DayOfWeek", "Quarter",
            "DayOfYear", "WeekOfYear",
        ] + [f"{col}_Encoded" for col in self._CATEGORICAL_COLS
             if col in df.columns]

        return df

    # ========================================================================
    #  Training Pipeline
    # ========================================================================

    def train(self, test_size: float = 0.2, random_state: int = 42) -> dict:
        """
        Full training pipeline: feature engineering, train/test split,
        train both models, evaluate, and save the best.

        Args:
            test_size: Fraction of data for testing.
            random_state: Random seed for reproducibility.

        Returns:
            Dictionary with model comparison metrics.
        """
        print(header("MACHINE LEARNING PIPELINE"))

        # Feature engineering
        print(sub_header("Feature Engineering"))
        df = self._engineer_features()
        print(f"  Features: {len(self._features)}")
        for f in self._features:
            print(f"    - {f}")

        X = df[self._features].values
        y = df["Sales"].values

        # Train/test split
        print(sub_header("Train/Test Split"))
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        print(f"  Training samples: {len(X_train):,}")
        print(f"  Testing samples:  {len(X_test):,}")

        # Train Linear Regression
        print(sub_header("Training Linear Regression"))
        lr = LinearRegression()
        lr.fit(X_train, y_train)
        lr_pred = lr.predict(X_test)
        lr_metrics = self._evaluate(y_test, lr_pred)
        self._metrics["Linear Regression"] = lr_metrics
        self._print_metrics("Linear Regression", lr_metrics)

        # Train Random Forest
        print(sub_header("Training Random Forest Regressor"))
        rf = RandomForestRegressor(
            n_estimators=100, max_depth=15,
            random_state=random_state, n_jobs=-1,
        )
        rf.fit(X_train, y_train)
        rf_pred = rf.predict(X_test)
        rf_metrics = self._evaluate(y_test, rf_pred)
        self._metrics["Random Forest"] = rf_metrics
        self._print_metrics("Random Forest", rf_metrics)

        # Compare and select best model
        print(sub_header("Model Comparison"))
        print_table(
            ["Model", "MAE", "RMSE", "R2 Score"],
            [
                [
                    name,
                    currency(m["MAE"]),
                    currency(m["RMSE"]),
                    f"{m['R2']:.4f}",
                ]
                for name, m in self._metrics.items()
            ],
        )

        # Select best by R2 score
        if rf_metrics["R2"] >= lr_metrics["R2"]:
            self._best_model = rf
            self._best_model_name = "Random Forest"
        else:
            self._best_model = lr
            self._best_model_name = "Linear Regression"

        print(f"\n  * Best Model: {self._best_model_name}")

        # Feature importance (Random Forest)
        if isinstance(self._best_model, RandomForestRegressor):
            print(sub_header("Feature Importance (Top 10)"))
            importances = self._best_model.feature_importances_
            indices = np.argsort(importances)[::-1][:10]
            print_table(
                ["Feature", "Importance"],
                [
                    [self._features[i], f"{importances[i]:.4f}"]
                    for i in indices
                ],
            )

        # Save best model
        self._save_model()
        self._is_trained = True

        return self._metrics

    def _evaluate(self, y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
        """Calculate evaluation metrics."""
        return {
            "MAE": float(mean_absolute_error(y_true, y_pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "R2": float(r2_score(y_true, y_pred)),
        }

    def _print_metrics(self, name: str, metrics: dict[str, float]) -> None:
        """Print evaluation metrics for a model."""
        print(f"  MAE:      {currency(metrics['MAE'])}")
        print(f"  RMSE:     {currency(metrics['RMSE'])}")
        print(f"  R2 Score: {metrics['R2']:.4f}")

    # ========================================================================
    #  Model Persistence
    # ========================================================================

    def _save_model(self) -> None:
        """Save the best model and metadata to disk."""
        ensure_directories()
        model_data = {
            "model": self._best_model,
            "model_name": self._best_model_name,
            "features": self._features,
            "encoders": self._encoders,
            "metrics": self._metrics,
        }
        with open(MODEL_PATH, "wb") as f:
            pickle.dump(model_data, f)
        print(f"\n  [OK] Model saved to {MODEL_PATH}")

    def load_model(self) -> bool:
        """
        Load a previously saved model from disk.

        Returns:
            True if the model was loaded successfully.
        """
        if not os.path.exists(MODEL_PATH):
            print("  [!] No saved model found. Train a model first.")
            return False

        with open(MODEL_PATH, "rb") as f:
            model_data = pickle.load(f)

        self._best_model = model_data["model"]
        self._best_model_name = model_data["model_name"]
        self._features = model_data["features"]
        self._encoders = model_data["encoders"]
        self._metrics = model_data["metrics"]
        self._is_trained = True

        print(f"  [OK] Loaded {self._best_model_name} model")
        return True

    # ========================================================================
    #  Prediction
    # ========================================================================

    def predict(self, input_data: dict[str, any]) -> float:
        """
        Predict sales for a given set of input features.

        Args:
            input_data: Dictionary with feature values.

        Returns:
            Predicted sales value.
        """
        if not self._is_trained:
            raise RuntimeError("Model not trained. Call train() or load_model() first.")

        # Build feature vector
        feature_values = []
        for feat in self._features:
            if feat.endswith("_Encoded"):
                col_name = feat.replace("_Encoded", "")
                encoder = self._encoders.get(col_name)
                raw_value = str(input_data.get(col_name, "Unknown"))
                if encoder and raw_value in encoder.classes_:
                    feature_values.append(encoder.transform([raw_value])[0])
                else:
                    feature_values.append(0)
            else:
                feature_values.append(float(input_data.get(feat, 0)))

        X = np.array([feature_values])
        prediction = self._best_model.predict(X)[0]
        return max(0.0, float(prediction))

    def get_metrics(self) -> dict[str, dict[str, float]]:
        """Return the training metrics for both models."""
        return self._metrics

    def get_best_model_name(self) -> str:
        """Return the name of the best model."""
        return self._best_model_name
