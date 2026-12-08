# Imagen oficial de Ultralytics (CPU) con versión fija: trae ultralytics, torch, opencv, pandas y pillow
FROM ultralytics/ultralytics:8.4.230-cpu

# JupyterLab para ejecutar notebooks, y pandas (la imagen no lo trae y el notebook lo usa)
RUN pip install --no-cache-dir jupyterlab pandas

# El código del proyecto llega montado como volumen en /proyecto
WORKDIR /proyecto

# Lanza Jupyter accesible desde fuera del contenedor (el token por defecto sigue activo)
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root", "--ServerApp.root_dir=/proyecto"]
