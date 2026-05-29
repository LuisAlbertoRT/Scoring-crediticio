import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))

from scoring_crediticio.data import generate_sample_data, save_model
from scoring_crediticio.model import train_and_evaluate


def main() -> None:
    print("Generando datos de ejemplo...")
    data = generate_sample_data(1500)
    print("Entrenando el modelo...")
    model, metrics = train_and_evaluate(data)
    save_model(model, "credit_score_model.joblib")
    print("Modelo guardado en credit_score_model.joblib")
    print("Métricas de evaluación:")
    print(f"  Accuracy: {metrics['accuracy']:.4f}")
    print("  Report:")
    print(metrics["report"])


if __name__ == "__main__":
    main()
