from pathlib import Path
from typing import Dict, Iterable, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer

from .schemas import ComplaintPrediction


DEFAULT_RESOLUTION_HOURS = {
    "Self Service": 2.0,
    "Assisted Chat": 8.0,
    "Discount Incentive": 24.0,
    "Refund": 72.0,
    "Escalation": 120.0,
}

SEVERITY_LABELS = {
    "low": "Low",
    "med": "Medium",
    "medium": "Medium",
    "high": "High",
}

RESOLUTION_LABELS = {
    "self_service_info": "Self Service",
    "assisted_chat": "Assisted Chat",
    "agent_escalation": "Escalation",
    "discount_incentive": "Discount Incentive",
    "refund": "Refund",
    "unresolved": "Escalation",
}


class ComplaintIntelligenceLayer:
    """Independent supervised models trained only on complaint-side data."""

    def __init__(
        self,
        numeric_features: Iterable[str],
        categorical_features: Iterable[str] = (),
        text_column: str = "complaint_text",
        random_state: int = 42,
    ):
        self.numeric_features = list(numeric_features)
        self.categorical_features = list(categorical_features)
        self.text_column = text_column
        self.random_state = random_state
        self.models: Dict[str, Pipeline] = {}

    def _preprocessor(self) -> ColumnTransformer:
        transformers = []
        if self.numeric_features:
            numeric = Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ])
            transformers.append(("numeric", numeric, self.numeric_features))
        if self.categorical_features:
            categorical = Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("one_hot", OneHotEncoder(handle_unknown="ignore")),
            ])
            transformers.append(("categorical", categorical, self.categorical_features))
        transformers.append(("text", TfidfVectorizer(max_features=5000, ngram_range=(1, 2)), self.text_column))
        return ColumnTransformer(transformers)

    def _classifier(self, y: pd.Series):
        if y.nunique() < 2:
            return DummyClassifier(strategy="constant", constant=y.iloc[0])
        return LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=self.random_state
        )

    def fit(
        self,
        data: pd.DataFrame,
        propensity_target: str = "complaint_occurred",
        severity_target: str = "severity",
        resolution_target: str = "resolution_type",
        time_target: str = "resolution_time_hours",
    ) -> "ComplaintIntelligenceLayer":
        required = set(self.numeric_features + self.categorical_features + [
            self.text_column, propensity_target, severity_target, resolution_target
        ])
        missing = sorted(required - set(data.columns))
        if missing:
            raise ValueError(f"Complaint training data is missing columns: {missing}")
        frame = data.copy()
        frame[self.text_column] = frame[self.text_column].fillna("").astype(str)
        frame[severity_target] = frame[severity_target].map(
            lambda value: SEVERITY_LABELS.get(str(value).strip().lower(), value)
            if pd.notna(value) else value
        )
        frame[resolution_target] = frame[resolution_target].map(
            lambda value: RESOLUTION_LABELS.get(str(value).strip().lower(), value)
            if pd.notna(value) else value
        )
        targets = {
            "propensity": (propensity_target, self._classifier(frame[propensity_target].dropna())),
            "severity": (severity_target, self._classifier(frame[severity_target].dropna())),
        }
        for name, (column, estimator) in targets.items():
            usable = frame[frame[column].notna()]
            if usable.empty:
                raise ValueError(f"Target column {column!r} contains no labelled rows")
            model = Pipeline([("features", self._preprocessor()), ("model", estimator)])
            model.fit(usable, usable[column])
            self.models[name] = model
        resolution_rows = frame[frame[resolution_target].notna()]
        if resolution_rows.empty:
            raise ValueError(f"Target column {resolution_target!r} contains no labelled rows")
        resolution_model = Pipeline([
            ("features", self._preprocessor()),
            ("model", self._classifier(resolution_rows[resolution_target])),
        ])
        resolution_model.fit(resolution_rows, resolution_rows[resolution_target])
        self.models["resolution"] = resolution_model
        if time_target in frame.columns and frame[time_target].notna().sum() >= 2:
            usable = frame[frame[time_target].notna()]
            time_model = Pipeline([
                ("features", self._preprocessor()),
                ("model", Ridge(alpha=1.0, solver="lsqr")),
            ])
            time_model.fit(usable, usable[time_target].astype(float))
            self.models["time"] = time_model
        return self

    def _frame(self, purchase_probability: float, features: Dict, complaint_text: str) -> pd.DataFrame:
        row = dict(features)
        row["purchase_probability"] = purchase_probability
        row[self.text_column] = complaint_text or ""
        expected = self.numeric_features + self.categorical_features + [self.text_column]
        missing = [column for column in expected if column not in row]
        if missing:
            raise ValueError(f"Complaint inference input is missing fields: {missing}")
        return pd.DataFrame([{column: row[column] for column in expected}])

    def predict(self, purchase_probability: float, features: Dict, complaint_text: str = "") -> ComplaintPrediction:
        required_models = {"propensity", "severity", "resolution"}
        if not required_models.issubset(self.models):
            raise RuntimeError("ComplaintIntelligenceLayer must be fitted or loaded before prediction")
        frame = self._frame(purchase_probability, features, complaint_text)
        propensity_model = self.models["propensity"]
        classes = list(propensity_model.named_steps["model"].classes_)
        probabilities = propensity_model.predict_proba(frame)[0]
        if 1 in classes:
            propensity = float(probabilities[classes.index(1)])
        else:
            propensity = 0.0
        propensity = float(np.clip(propensity, 0.0, 1.0))
        severity = str(self.models["severity"].predict(frame)[0])
        resolution = str(self.models["resolution"].predict(frame)[0])
        if "time" in self.models:
            hours = max(0.0, float(self.models["time"].predict(frame)[0]))
        else:
            hours = DEFAULT_RESOLUTION_HOURS.get(resolution, 48.0)
        rounded_hours = round(hours)
        time_label = f"{rounded_hours} hour" if rounded_hours == 1 else f"{rounded_hours} hours"
        return ComplaintPrediction(
            complaint_propensity=propensity,
            severity=severity,
            resolution_type=resolution,
            estimated_resolution_time=time_label,
        )

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path) -> "ComplaintIntelligenceLayer":
        layer = joblib.load(path)
        if not isinstance(layer, cls):
            raise TypeError("Artifact is not a ComplaintIntelligenceLayer")
        return layer
