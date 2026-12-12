# Reanuda un entrenamiento cortado (baseline: reinicio de Windows en la época 28; mejora1: fin de clase)
# dentro del MISMO run de MLflow. Run y carpeta por variables de entorno (por defecto, el baseline).
import os
import mlflow
from ultralytics import YOLO

RUN_ID = os.environ.get("RUN_ID", "43c7682414554977bb96316cfe1bad49")  # run de MLflow que quedó en RUNNING
NOMBRE = os.environ.get("NOMBRE_RUN", "baseline")                      # carpeta en models/runs/
ya_registrados = mlflow.get_run(RUN_ID).data.params

# MLflow no deja cambiar un parámetro ya guardado (p. ej. resume=False -> ruta de last.pt):
# solo se registran los que no existían, para que el callback de Ultralytics no falle.
_original = mlflow.log_params
mlflow.log_params = lambda p, *a, **k: _original({c: v for c, v in p.items() if c not in ya_registrados}, *a, **k)

mlflow.start_run(run_id=RUN_ID)  # Ultralytics usa el run activo en vez de crear otro
YOLO(f"/proyecto/models/runs/{NOMBRE}/weights/last.pt").train(resume=True)
mlflow.end_run()
print("FIN reanudar")
