"""Optional learned scoring: per-timestamp detector features and an XGBoost classifier.

Not used unless `ml_model_path` points to a trained model. Train with
`MLModelManager().train("labels.csv")`, where the CSV has the feature columns plus a
0/1 `viral` column.
"""
import logging

import numpy as np
import pandas as pd

from ..config import DetectionMethod
from ..models import DetectionResult

logger = logging.getLogger(__name__)


def feature_names() -> list[str]:
    return [f"{m.value}_{stat}" for m in DetectionMethod for stat in ("mean", "std")]


class FeatureExtractor:
    def __init__(self):
        self.feature_names = feature_names()

    def extract(self, all_results: dict[float, list[DetectionResult]]) -> pd.DataFrame:
        """One row per timestamp: mean/std score of each detector at that time."""
        rows = [{"timestamp": ts, "method": d.method.value, "score": d.score}
                for ts, dets in all_results.items() for d in dets]
        if not rows:
            return pd.DataFrame(columns=self.feature_names + ["timestamp"])
        df = pd.DataFrame(rows)
        df["timestamp"] = df["timestamp"].round(2)
        grouped = df.groupby(["timestamp", "method"])["score"].agg(["mean", "std"]).unstack(fill_value=0)
        grouped.columns = [f"{method}_{stat}" for stat, method in grouped.columns]  # type: ignore[attr-defined]
        for name in self.feature_names:
            if name not in grouped.columns:
                grouped[name] = 0.0
        grouped = grouped.fillna(0.0).reset_index()
        return grouped[self.feature_names + ["timestamp"]]


class MLModelManager:
    def __init__(self, model_path: str = "viral_model.pkl"):
        self.model_path = model_path
        self.model = None
        self.scaler = None
        self.feature_names = feature_names()

    def train(self, csv_path: str) -> None:
        import joblib
        import xgboost as xgb
        from sklearn.preprocessing import StandardScaler
        df = pd.read_csv(csv_path)
        for col in self.feature_names:
            if col not in df:
                df[col] = 0.0
        X, y = df[self.feature_names], df["viral"]
        counts = np.bincount(y)
        spw = counts[0] / counts[1] if len(counts) > 1 and counts[1] > 0 else 1.0
        self.scaler = StandardScaler()
        self.model = xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.05,
                                       scale_pos_weight=spw, random_state=42)
        self.model.fit(self.scaler.fit_transform(X), y)
        joblib.dump({"model": self.model, "scaler": self.scaler, "feature_names": self.feature_names}, self.model_path)
        logger.info(f"Model trained and saved to {self.model_path}")

    def load(self) -> bool:
        try:
            import joblib
            data = joblib.load(self.model_path)
            self.model, self.scaler, self.feature_names = data["model"], data["scaler"], data["feature_names"]
            return True
        except Exception as e:
            logger.warning(f"ML model not loaded ({e}); using detector scores only")
            return False

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        if self.model is None or self.scaler is None:
            raise ValueError("Model not loaded")
        X = features[self.feature_names].fillna(0)
        return self.model.predict_proba(self.scaler.transform(X))[:, 1] * 100
