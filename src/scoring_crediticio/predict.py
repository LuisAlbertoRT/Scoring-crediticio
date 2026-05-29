import pandas as pd

from .data import load_model


def predict_score(model, X: pd.DataFrame) -> pd.Series:
    proba = model.predict_proba(X)[:, 1]
    return pd.Series(proba, index=X.index)


def predict_risk(model, X: pd.DataFrame) -> pd.DataFrame:
    score = predict_score(model, X)
    return pd.DataFrame(
        {
            "probabilidad_aprobacion": score,
            "decision": score.apply(lambda p: "Aprobado" if p >= 0.5 else "Rechazado"),
        }
    )


def load_saved_model(path: str):
    return load_model(path)
