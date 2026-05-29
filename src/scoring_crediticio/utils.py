from typing import List

NUMERIC_FEATURES = [
    "edad",
    "ingreso_mensual",
    "deuda_total",
    "antiguedad_laboral_anios",
]

CATEGORICAL_FEATURES = [
    "estado_civil",
    "tipo_empleo",
    "educacion",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

def get_feature_names() -> List[str]:
    return ALL_FEATURES
