from pathlib import Path
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .utils import ALL_FEATURES


def load_data(path: str) -> pd.DataFrame:
    """Carga datos desde un archivo CSV."""
    return pd.read_csv(Path(path))


def save_model(model, path: str) -> None:
    """Guarda el modelo entrenado en disco."""
    joblib.dump(model, Path(path))


def load_model(path: str):
    """Carga un modelo guardado desde disco."""
    return joblib.load(Path(path))


def split_data(
    data: pd.DataFrame,
    target: str = "aprobado",
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Divide los datos en conjunto de entrenamiento y prueba."""
    X = data[ALL_FEATURES]
    y = data[target]
    stratify = y if y.nunique() > 1 else None
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )


def generate_sample_data(n_samples: int = 1000, random_state: int = 42) -> pd.DataFrame:
    """Genera un conjunto de datos sintéticos para entrenamiento y prueba."""
    rng = np.random.default_rng(random_state)

    edad = rng.integers(18, 75, size=n_samples)
    ingreso_mensual = rng.normal(3000, 1200, size=n_samples).clip(400, 15000)
    deuda_total = rng.normal(900, 700, size=n_samples).clip(0, 12000)
    antiguedad_laboral_anios = rng.integers(0, 40, size=n_samples)

    estado_civil = rng.choice(["soltero", "casado", "divorciado", "viudo"], size=n_samples, p=[0.45, 0.35, 0.15, 0.05])
    tipo_empleo = rng.choice(["asalariado", "independiente", "desempleado"], size=n_samples, p=[0.6, 0.3, 0.1])
    educacion = rng.choice(["primaria", "secundaria", "universitario", "posgrado"], size=n_samples, p=[0.15, 0.35, 0.35, 0.15])

    score = (
        0.35 * (ingreso_mensual / 1000)
        - 0.25 * (deuda_total / 1000)
        + 0.06 * edad
        + 0.12 * antiguedad_laboral_anios
    )

    score += np.where(estado_civil == "casado", 0.4, 0.0)
    score += np.where(tipo_empleo == "desempleado", -0.9, 0.0)
    score += np.where(educacion == "universitario", 0.3, 0.0)
    score += np.where(educacion == "posgrado", 0.55, 0.0)

    probability = 1 / (1 + np.exp(-(score - 5.0) / 2.0))
    aprobado = rng.random(n_samples) < probability

    return pd.DataFrame(
        {
            "edad": edad,
            "ingreso_mensual": ingreso_mensual,
            "deuda_total": deuda_total,
            "antiguedad_laboral_anios": antiguedad_laboral_anios,
            "estado_civil": estado_civil,
            "tipo_empleo": tipo_empleo,
            "educacion": educacion,
            "aprobado": aprobado.astype(int),
        }
    )
