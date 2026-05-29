from typing import Dict, Tuple

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline

from .data import split_data
from .preprocessing import build_preprocessor


def build_model(random_state: int = 42) -> Pipeline:
    pipeline = Pipeline(
        [
            ("preprocessor", build_preprocessor()),
            ("classifier", RandomForestClassifier(n_estimators=150, random_state=random_state, n_jobs=-1)),
        ]
    )
    return pipeline


def train_model(X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    model = build_model()
    model.fit(X_train, y_train)
    return model


def evaluate_model(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, object]:
    y_pred = model.predict(X_test)
    report = classification_report(y_test, y_pred, output_dict=True)
    accuracy = accuracy_score(y_test, y_pred)
    return {
        "accuracy": accuracy,
        "report": report,
    }


def train_and_evaluate(data: pd.DataFrame, target: str = "aprobado") -> Tuple[Pipeline, Dict[str, object]]:
    X_train, X_test, y_train, y_test = split_data(data, target=target)
    model = train_model(X_train, y_train)
    metrics = evaluate_model(model, X_test, y_test)
    return model, metrics
