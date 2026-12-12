# Imagen oficial de Ultralytics (CPU) con versión fija: trae ultralytics, torch, opencv, pandas y pillow
FROM ultralytics/ultralytics:8.4.230-cpu

# JupyterLab para ejecutar notebooks, pandas (el notebook lo usa) y MLflow (seguimiento de experimentos;
# Ultralytics lo detecta solo y registra parámetros, métricas y pesos) y Gradio (app web de la demo)
RUN pip install --no-cache-dir jupyterlab==4.6.7 pandas==3.1.2 mlflow==3.18.1 gradio==6.33.0

# El código del proyecto llega montado como volumen en /proyecto
WORKDIR /proyecto

# Lanza Jupyter accesible desde fuera del contenedor (el token por defecto sigue activo)
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root", "--ServerApp.root_dir=/proyecto"]
