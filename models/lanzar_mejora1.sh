# 1) baseline evaluado a 960  2) entrenar y evaluar la mejora 1 (scale=0.9). Sin test.
cd /proyecto/models
NOMBRE_RUN=baseline jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 02_evaluar.ipynb > evaluar960.log 2>&1
echo "FIN evaluar codigo=$?" >> evaluar960.log
NOMBRE_RUN=mejora1_escala ESCALA=0.9 jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 02_mejora1.ipynb > mejora1.log 2>&1
echo "FIN codigo=$?" >> mejora1.log
