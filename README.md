# Scoring de Crédito

Proyecto escalable en Python para cálculo de score crediticio, diseñado para extenderse más adelante a una aplicación web.

## Estructura

- `src/scoring_crediticio/`
  - `data.py`: carga y generación de datos de ejemplo.
  - `preprocessing.py`: limpieza y transformación de variables.
  - `model.py`: construcción, entrenamiento y evaluación del modelo.
  - `predict.py`: funciones para predecir y convertir probabilidades en score.
  - `api.py`: ejemplo de API con FastAPI para uso futuro en la web.
- `scripts/`
  - `train_model.py`: script para entrenar y guardar el modelo.

## Requisitos

Instala con:

```bash
pip install -r requirements.txt
```

## Uso local

1. Entrena el modelo:

```bash
python scripts/train_model.py
```

2. Inicia la API de prueba:

```bash
python -m uvicorn scoring_crediticio.api:app --reload --port 8000
```

3. Abre la interfaz web en `http://127.0.0.1:8000/`.

4. Envía predicciones a `http://127.0.0.1:8000/predict`.

## Próximos pasos

- Conectar con datos reales de clientes.
- Ajustar ingeniería de variables y modelo.
- Implementar interfaz web con FastAPI o Flask.
- Desplegar en un servicio como Heroku, AWS, Azure o Vercel.
