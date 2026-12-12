# 1) reanudar mejora1_escala desde last.pt (ép. 11) en su run de MLflow  2) evaluarla a 960 (val, val_propia, val aumentada). Sin test.
cd /proyecto/models
RUN_ID=6f8e67d25ab6407188d77be678878429 NOMBRE_RUN=mejora1_escala python reanudar_baseline.py > reanudar_mejora1.log 2>&1
echo "FIN reanudar codigo=$?" >> reanudar_mejora1.log
NOMBRE_RUN=mejora1_escala ESCALA=0.9 IMGSZ_EVAL=960 jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 02_evaluar_mejora1.ipynb > evaluar_mejora1.log 2>&1
echo "FIN evaluar codigo=$?" >> evaluar_mejora1.log
