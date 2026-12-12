"""Exporta a CSV los runs del experimento de MLflow (solo lectura).

Uso (dentro del contenedor):
  python src/exportar_mlflow.py
Salida: reports/entrenamiento/mlflow_runs.csv
"""
import csv
import os
from datetime import datetime
from pathlib import Path

from mlflow.tracking import MlflowClient

# Misma URI y experimento que usa notebooks/02_entrenamiento.ipynb (variables de docker-compose.yml)
URI = os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000")
EXPERIMENTO = os.environ.get("MLFLOW_EXPERIMENT_NAME", "all-in-vision")
SALIDA = Path("reports/entrenamiento/mlflow_runs.csv")

# columna del CSV -> nombre del parámetro/métrica en MLflow (Ultralytics usa estos nombres)
PARAMS = {"épocas": "epochs", "imgsz": "imgsz", "scale": "scale", "mosaic": "mosaic",
          "fliplr": "fliplr", "lr0": "lr0"}
# (los runs de entrenamiento guardan metrics/...B; los de validación, val_propia_* y val_publica_aumentada_*)
METRICAS = {"mAP50-95": "metrics/mAP50-95B", "mAP50": "metrics/mAP50B",
            "precision": "metrics/precisionB", "recall": "metrics/recallB",
            "val_propia_mAP50-95": "val_propia_mAP50-95", "val_propia_mAP50": "val_propia_mAP50",
            "val_publica_aug_mAP50-95": "val_publica_aumentada_mAP50-95"}


def main():
    cliente = MlflowClient(tracking_uri=URI)
    exp = cliente.get_experiment_by_name(EXPERIMENTO)
    if exp is None:
        raise SystemExit(f"No existe el experimento {EXPERIMENTO!r} en {URI}")
    runs = cliente.search_runs([exp.experiment_id], order_by=["attributes.start_time ASC"],
                               max_results=1000)
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    cabecera = ["run_name", "run_id", "estado", "inicio", *PARAMS, *METRICAS]
    with open(SALIDA, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cabecera)
        for r in runs:
            inicio = datetime.fromtimestamp(r.info.start_time / 1000).strftime("%Y-%m-%d %H:%M")
            w.writerow([r.info.run_name, r.info.run_id[:8], r.info.status, inicio,
                        *[r.data.params.get(p, "") for p in PARAMS.values()],
                        *[r.data.metrics.get(m, "") for m in METRICAS.values()]])
    print(f"{len(runs)} runs -> {SALIDA}")


if __name__ == "__main__":
    main()
