# All-In Vision

**YOLO · Visión Artificial · CEBANC**

Detección de cartas de baraja francesa (52 clases) con YOLO, más una capa de lógica de póker (probabilidad de ganar con Monte Carlo) y blackjack (suma de la mano).

Proyecto de la tarea **YOLO (SAA, Unidad 5)** de la Especialización en IA y Big Data. Autores: Julen Altuna y Daniel.

## Idea

La entrada es vídeo en tiempo real de la cámara del móvil, fotograma a fotograma. YOLO detecta qué cartas hay y una lógica aparte, sin YOLO, calcula el resultado:

- **Póker:** probabilidad de ganar de cada mano por simulación Monte Carlo. La fase (flop, turn, river) se deduce del número de cartas comunitarias.
- **Blackjack:** suma, estrategia básica (pedir/plantarse/doblar/separar) y cuenta Hi-Lo.
- **Resultado dudoso:** reglas de la baraja (cartas repetidas, solapes, 6/9 con poca confianza). Si saltan, la app pide volver a enfocar.

YOLO solo hace la visión. Las probabilidades y la estrategia son código aparte.

## Estado

| Parte | Estado |
| --- | --- |
| Hello World con YOLO preentrenado | ✅ Hecho: `notebooks/01_hello_world.ipynb` |
| Entorno reproducible (Docker + Jupyter + MLflow) | ✅ Hecho |
| Dataset (Roboflow Universe + fotos propias: s01-s03 test, s04 validación, s05-s10 entrenamiento) | ✅ Hecho: [ficha del dataset](docs/ficha_dataset.md) |
| Definiciones previas (entrada, objetivo, medida de éxito...) | ✅ Hecho: [definiciones](docs/definiciones.md) |
| Baseline con MLflow | ✅ Hecho: `notebooks/02_entrenamiento.ipynb` (val propia 0,179) |
| Mejora 1: aumento de escala | ✅ Medida: val propia 0,179 → 0,194, pero 0 fotos correctas |
| Mejora 2: 126 fotos reales nuevas (Colab) | ✅ Medida: val propia 0,350, 2/23 fotos correctas |
| Mejora 3: ajuste a 960 px (Colab) | ✅ Medida, superada por la mejora 5: val propia 0,362, 5/23 correctas, 13,0 % de errores silenciosos, **15,8 FPS** (PyTorch, CPU) |
| Mejora 4: giros y perspectiva | ❌ Descartada: las cajas se agrandan al girar y todo empeora (0,362 → 0,340) |
| Predecir la mejora 3 a 1280 px | ❌ Descartado: mAP en empate, 10,6 FPS y los errores silenciosos suben del 13 % al 35 % |
| **Mejora 5: 20 variantes por foto propia, sin giros (Colab)** | ✅ **Elegida**: val propia **0,370**, pública aumentada 0,795, 7/23 correctas, 21,7 % de errores silenciosos (3 → 5 fotos), misma velocidad que la mejora 3 (`notebooks/06_mejora5_colab.ipynb`) |
| **Test final (s01-s03, 84 fotos)** | ✅ **Ejecutado una sola vez** con la mejora 5: mAP50 **0,894**, mAP50-95 0,405, **43/84 fotos correctas (51,2 %)**, errores silenciosos **11,9 %** con reglas (47,6 % sin reglas), 0 confusiones 6↔9 (`models/03_test_final.ipynb`, informe apartado 7) |
| Comparación YOLO frente a DETR | ✅ Medida en CPU: [comparación](docs/comparacion_yolo_detr.md) (sin entrenar DETR) |
| Lógica de póker y blackjack | ✅ Hecho: [lógica del juego](docs/logica_juego.md) · 92 pruebas |
| Análisis de riesgo según el RIA | ✅ Hecho: [riesgo mínimo](docs/riesgo_ria.md) |

Cifras y razones en el [informe](docs/informe.md) (apartados 6 a 8).

> **Aviso de uso:** herramienta de aprendizaje, solo para mayores de 18 años y **sin dinero real**. No usarla en partidas con dinero. Las cartas las detecta una IA que puede equivocarse: la recomendación es orientativa.

## Cómo ejecutarlo

### Opción A: Docker con Jupyter (local, vía recomendada)

Requisito: [Docker Desktop](https://www.docker.com/products/docker-desktop/).

```bash
git clone https://github.com/altu44/all-in-vision.git
cd all-in-vision
docker compose up -d --build     # construye la imagen (la primera vez tarda) y arranca Jupyter y MLflow
docker compose logs jupyter      # copia la URL http://127.0.0.1:8888/lab?token=...
```

Abre la URL en el navegador y entra en `notebooks/`. El seguimiento de experimentos está en MLflow: http://127.0.0.1:5000 (experimento `all-in-vision`). Para apagarlo: `docker compose down`.

- `requirements.txt` lista las mismas versiones para quien prefiera un entorno propio de Python, pero la vía recomendada es Docker.
- La imagen parte de `ultralytics/ultralytics:8.4.230-cpu` (versión fija) y añade JupyterLab, pandas y MLflow.
- Jupyter y MLflow solo escuchan en `127.0.0.1`, así que no son accesibles desde otros equipos de la red.
- MLflow guarda los runs en `mlruns/` (SQLite y artefactos), que no va a git.
- La carpeta del repositorio se monta en `/proyecto`: lo que se guarda en Jupyter aparece en el repo.

### Opción B: Google Colab

Abre `notebooks/01_hello_world.ipynb` desde GitHub en Colab (*Archivo → Abrir cuaderno → GitHub*). El notebook detecta Colab, instala Ultralytics y monta Google Drive. Las imágenes se leen de `MyDrive/YOLO/HelloWorld/{lote_comun,propias}`.

## Hello World

Detector `yolo26n.pt` preentrenado en COCO (80 clases), con umbrales de confianza 0,25 y 0,50.

**Entrada** (en local: `data/hello_world/`, que no va a git):

- `lote_comun/`: imágenes del lote común. Si está vacía, se descargan las muestras de Ultralytics `bus.jpg` y `zidane.jpg`.
- `propias/`: fotos propias, en concreto una escena sencilla, una difícil y otra sin objetos de las clases evaluadas.

**Salida** (en `reports/hello_world/`):

- `detecciones.csv` y `detecciones.json`: imagen, umbral, clase, confianza y coordenadas `x1, y1, x2, y2` de la caja. Las imágenes sin detecciones aparecen con la clase vacía.
- `<grupo>_conf<umbral>/`: imágenes con las cajas dibujadas.

Ejemplo de salida:

| imagen | umbral | clase | confianza |
| --- | --- | --- | --- |
| 02_dificil.jpg | 0,25 | cup | 0,615 |
| 02_dificil.jpg | 0,25 | book | 0,469 |
| 02_dificil.jpg | 0,50 | cup | 0,615 |
| 03_sin_objetos.jpg | 0,25 / 0,50 | (sin detecciones) | |

Conclusión: el modelo preentrenado no conoce la clase "carta". Detecta la taza, pero toma la reina de picas por un libro (falso positivo, que desaparece con el umbral 0,50). Por eso hay que entrenarlo con un dataset de cartas.

## Datos

Detalle completo en la [ficha del dataset](docs/ficha_dataset.md).

| Conjunto | Origen | Imágenes | Uso |
| --- | --- | --- | --- |
| train | Dataset público de Roboflow Universe (720x720, 52 clases) | 7070 | Ajustar los pesos |
| val pública | Mismo dataset | 2020 | Validación durante el entrenamiento |
| val pública aumentada | Una variante transformada de cada imagen de val | 2020 | Elegir modelo (criterio 2) |
| val propia | Nuestras fotos, sesión s04 (23 originales + 270 variantes) | 293 | Elegir modelo (criterio 1) |
| train propio | Nuestras fotos, sesiones s05-s10 (126 fotos, Roboflow v4) | 126 | Solo entrenamiento, desde la mejora 2 (en la mejora 5, con 20 variantes por foto) |
| test | Nuestras fotos, sesiones s01-s03 (84 originales + 1384 variantes) | 1468 | Examen final, **una sola vez** |

Las variantes (rotación, luz, desenfoque...) se generan con `src/aumentar_test.py`. Las variantes de una foto nunca se reparten entre conjuntos. La métrica principal del test son las 84 fotos originales; las variantes miden la robustez.

## Datos y pesos

- **Dataset público:** [Playing Cards v3 (`original_raw-images`)](https://universe.roboflow.com/augmented-startups/playing-cards-ow27d/dataset/3), de Roboflow Universe. Se exporta en formato YOLO y va en `data/cartas/` (con su `data.yaml`).
- **Fotos propias:** la exportación YOLO de nuestro proyecto de Roboflow (v3, sin *Resize*, para s01-s04; v4 con las sesiones s05-s10) va en `data/propias/roboflow/`. **No se publican** por privacidad (salen personas y habitaciones), así que `data/propias/` no está en el repositorio.
- **Orden de pasos:** 1) descargar `data/cartas/` y `data/propias/roboflow/`; 2) `python src/aumentar_test.py --entrada data/propias/roboflow --sesiones s01,s02,s03 --min 14 --max 19` genera `data/propias/test_aumentado`, y con `--sesiones s04 --salida data/propias/val_propia` la val propia (ver la cabecera del script); 3) entrenar con `notebooks/02_entrenamiento.ipynb`; 4) evaluar con el mismo notebook.

### Pesos del modelo

Los `.pt` entrenados **no están en git** (pesan y `*.pt` está en `.gitignore`). Hay dos vías:

1. **Reproducirlos en Colab:** `notebooks/03_mejora2_colab.ipynb` → `notebooks/04_mejora3_colab.ipynb` (la mejora 3 parte de la 2). Necesitan una **clave de Roboflow** (`ROBOFLOW_API_KEY`, nunca en git) y acceso a nuestro dataset propio v4, que es privado. Sin esa clave solo se puede reproducir el baseline con `notebooks/02_entrenamiento.ipynb`.
2. **Descargarlos** de un enlace que se añadirá al publicar la versión final: **[enlace de descarga: pendiente]**.

Los ejemplos de abajo usan los pesos de la mejora 5 en `models/runs/mejora5_aumento/weights/best.pt` (el baseline queda como referencia, no como modelo de uso).

## Entrenamiento

Notebook `notebooks/02_entrenamiento.ipynb`, modelo `yolo26n.pt` ajustado a las 52 cartas en CPU (unos 25 min por época), sin volteos (`fliplr=0`, `flipud=0`) porque una carta reflejada no existe. Los parámetros se cambian con variables de entorno: `EPOCAS`, `NOMBRE_RUN`, `ESCALA` e `IMGSZ_EVAL`.

**Criterio para elegir modelo:** mAP50-95 en la val propia, luego en la val pública aumentada y, si empatan, FPS. La val pública se satura (mAP50 0,99 desde la época 6) y no sirve para comparar.

**Baseline** (30 épocas, `imgsz=640`). Resultados en `reports/entrenamiento/`:

| Conjunto | mAP50 | mAP50-95 |
| --- | --- | --- |
| Val pública | 0,9999 | 0,959 |
| Val propia, evaluada a 640 | 0,113 | 0,038 |
| Val propia, evaluada a 960 | 0,481 | 0,179 |
| Val pública aumentada, evaluada a 960 | 0,984 | 0,765 |

Hallazgo: nuestras fotos son de 720x1280 y a 640 se reducen a la mitad, así que las cartas quedan mucho más pequeñas que en el dataset público. Solo con evaluarlas a 960 el mAP50-95 de la val propia se multiplica casi por 5. Por eso nuestras fotos se evalúan a 960 (`IMGSZ_EVAL`).

**Mejora 1**: igual que el baseline pero con `scale=0.9` en lugar de 0,5 (zoom aleatorio del 10 % al 190 %), para que el modelo vea también cartas pequeñas. Es el único cambio, así que la comparación es limpia. Resultado (mAP50-95 a 960): val propia 0,179 → **0,194** y val pública aumentada 0,765 → **0,774**. Gana, pero poco, y no sube las fotos totalmente correctas (ver informe, apartados 6.2 y 6.3).

## Lógica del juego y demo

YOLO solo detecta las esquinas de las cartas. `src/predecir.py` lleva cada fotograma por el resto del camino: limpia las detecciones con las reglas de la baraja, separa las cartas del jugador (mitad de abajo) de las de la mesa o el crupier (mitad de arriba) y calcula la recomendación. Si alguna regla salta, no recomienda nada y pide volver a enfocar. Detalles, supuestos y límites en [docs/logica_juego.md](docs/logica_juego.md).

```bash
# Dentro del contenedor (docker compose up -d)
docker compose exec jupyter python /proyecto/src/predecir.py --fuente /proyecto/data/propias/demo/clip.mp4 --juego poker

# Lo mismo, guardando el vídeo con las cajas y el texto de la app (vídeo de demo)
docker compose exec jupyter python /proyecto/src/predecir.py --fuente /proyecto/data/propias/demo/clip.mp4 --juego poker --guardar /proyecto/data/propias/demo/salida.mp4

# Curva "callar o equivocarse" (barrido del umbral de confianza; luego src/graficar_barrido.py --csv ..._barrido.csv)
docker compose exec jupyter python /proyecto/src/caso_de_uso.py --pesos models/runs/mejora5_aumento/weights/best.pt --carpeta data/propias/val_propia --patron "*_orig*" --imgsz 960 --barrido --salida reports/entrenamiento/caso_uso_mejora5_val_propia_orig.csv

# Pruebas (91; la lógica no necesita Docker ni YOLO)
python -m unittest discover -s tests -v
```

`--fuente` admite un vídeo, una foto o `0` (webcam), y `--juego` puede ser `poker` o `blackjack`. Si `--guardar` acaba en `.jpg`, se guarda solo el último fotograma. Con `--guardar` se dibuja además un marcador inferior estilo retransmisión (probabilidad de ganar o riesgo de pasarse, y la acción; la barra se mueve con suavizado en vídeo); `--sin-marcador` lo quita.

Ejemplo de salida real (con el baseline, fotograma 30 de un vídeo nuestro con un 3♦ sobre la mesa):

```
--- fotograma 30 ---
jugador: - | mesa: 2D
aviso: 3D (0.65) descartada: se solapa con 2D (0.80)
⚠ vuelve a enfocar

30 fotogramas | YOLO 230 ms/fot | lógica 0 ms/fot | 4.35 FPS medios
```

El modelo confunde el 3♦ con un 2♦ en las dos esquinas, y en una de ellas también ve el 3♦. Las dos clases compiten por la misma esquina, así que la regla R1 da el aviso y la app no da una recomendación equivocada. Los FPS de este ejemplo están medidos en CPU con un entrenamiento en marcha; con la CPU libre, el modelo va a 15,8 FPS (solo YOLO, PyTorch; medido con la mejora 3, que tiene la misma arquitectura que la 5).

**Entrada y salida de ejemplo** (foto del dataset público, no nuestra): `examples/entrada/carta_publica.jpg` produce `examples/salida/carta_publica_resultado.jpg` (cajas) y `.txt` (texto de la app): jugador 6♦ 8♠ (14) contra un 5♣ del crupier → **plantarse**. Con una foto suelta se usa `--votos 1/1`, porque la votación por defecto (3 de 5) necesita varios fotogramas.

```bash
docker compose exec jupyter python /proyecto/src/predecir.py --fuente examples/entrada/carta_publica.jpg --juego blackjack --votos 1/1 --pesos models/runs/mejora5_aumento/weights/best.pt --guardar examples/salida/carta_publica_resultado.jpg
```

## App web (demo en directo)

`src/app.py` es una web (Gradio) donde subes o haces una foto de la mesa, eliges póker o blackjack y te devuelve la imagen con las cajas, el marcador y la recomendación, que además lee en voz alta.

```bash
docker compose exec jupyter python /proyecto/src/app.py   # y abrir http://127.0.0.1:7860
```

- **Desde el móvil (misma wifi):** arranca los contenedores con `APP_HOST=0.0.0.0 docker compose up -d` (por defecto el puerto solo se abre en este equipo; con 0.0.0.0 cualquiera de esa red puede usar la app). Busca la IP del PC con `ipconfig` y abre `http://IP-DEL-PC:7860`. En el móvil la webcam del navegador exige HTTPS: con `demo_movil.ps1` la app se sirve por HTTPS con un certificado propio (ver abajo); con http, usa "subir foto", que en el móvil permite hacerla con la cámara.
- **Demo con el móvil en un comando:** `powershell -ExecutionPolicy Bypass -File demo_movil.ps1` arranca Docker con el puerto abierto a la red, lanza la app y enseña la dirección para el móvil. Al acabar, `demo_fin.ps1` la cierra y vuelve a dejar el puerto solo en este equipo. Al tocar la foto, el móvil abre directamente la cámara trasera. La app va por `https://IP:7860` con un certificado autofirmado (se genera en cada arranque, dura 30 días y no se guarda en el repo): la primera vez Chrome dirá "La conexión no es privada"; pulsa *Configuración avanzada* → *Acceder a IP (sitio no seguro)*. Con eso la pestaña Tiempo real puede usar la cámara; ya no hace falta `chrome://flags`.
- **Instalarla como app en el móvil:** con la app abierta, en Android (Chrome) menú ⋮ → *Añadir a pantalla de inicio* (o *Instalar app*); en iPhone (Safari) botón Compartir → *Añadir a pantalla de inicio*. Queda el icono de All-In Vision y se abre a pantalla completa. Sin HTTPS, Android puede crear solo un acceso directo que se abre con la barra del navegador; funciona igual. Sin wifi del centro: activa la zona wifi del móvil y conecta el portátil a ella.
- **HTTPS y móvil:** la cámara del navegador exige HTTPS; `demo_movil.ps1` lo resuelve con el certificado autofirmado .
- **Webcam del Pixel por USB:** opción principal de la demo en directo: el Pixel como cámara web por cable USB (modo cámara web de Android), que no depende de la red; se elige en la pestaña Tiempo real. El plan B es el móvil por wifi con https.
- **Al terminar:** `demo_fin.ps1` cierra la app y deja el puerto solo en este equipo.
- **Voz:** la genera el propio navegador (SpeechSynthesis); no se envía nada a servicios externos. Se desactiva con la casilla "Leer en voz alta".

## Estructura

```
all-in-vision/
├── Dockerfile               ← imagen con Ultralytics + JupyterLab
├── docker-compose.yml       ← Jupyter (127.0.0.1:8888) y MLflow (127.0.0.1:5000)
├── configs/data.yaml        ← rutas de train, val y test y las 52 clases
├── docs/guia_fotos_mejora2.md ← guía para hacer y etiquetar las fotos nuevas de la mejora 2
├── docs/                    ← ficha del dataset, definiciones previas, lógica del juego, riesgo RIA, comparación YOLO-DETR y plantilla de autorización de imagen
├── notebooks/
│   ├── 01_hello_world.ipynb
│   ├── 02_entrenamiento.ipynb
│   ├── 03_mejora2_colab.ipynb  ← mejora 2 en Google Colab (GPU)
│   ├── 04_mejora3_colab.ipynb  ← mejora 3 (960 px)
│   ├── 05_mejora4_colab.ipynb  ← mejora 4 (giros; descartada)
│   └── 06_mejora5_colab.ipynb  ← mejora 5 (20 variantes por foto, sin giros; elegida)
├── src/aumentar_test.py     ← genera las variantes de nuestras fotos (val propia y test)
├── src/cartas.py            ← limpia las detecciones de YOLO con las reglas de la baraja
├── src/poker.py             ← Texas Hold'em: evaluar manos, probabilidad de ganar y recomendación
├── src/blackjack.py         ← Blackjack: estrategia básica y contador Hi-Lo
├── src/app.py               ← app web (Gradio) para la demo en directo: foto → recomendación (con voz)
├── src/predecir.py          ← vídeo/foto/webcam → YOLO → reglas → recomendación (se ejecuta en el contenedor)
├── src/graficar_barrido.py  ← dibuja la curva "callar o equivocarse" (umbral de confianza) desde *_barrido.csv
├── src/caso_de_uso.py       ← curva "callar o equivocarse" (barrido del umbral de confianza)
├── src/exportar_mlflow.py   ← vuelca los runs de MLflow a reports/entrenamiento/mlflow_runs.csv
├── examples/                ← entrada y salida de ejemplo (foto pública)
├── src/preparar_mejora2.py  ← prepara los datos de la mejora 2 (fotos reales nuevas + sintético, sin s01-s04)
├── src/medir_formatos.py    ← mide FPS y tamaño de los pesos en PyTorch, ONNX y OpenVINO
├── tests/                   ← pruebas unitarias; ejecutar con `python -m unittest discover -s tests -v`
├── reports/
│   ├── hello_world/         ← evidencias del Hello World (CSV, JSON, imágenes con cajas)
│   ├── entrenamiento/       ← métricas de cada modelo (CSV)
│   └── figures/             ← figuras para el informe
├── data/                    ← imágenes (no va a git)
├── models/*.ipynb           ← notebooks de evaluación (02_evaluar*, 02_mejora1, 02_hasta_validacion) y 03_test_final (test, una sola vez)
├── models/                  ← el resto (pesos .pt, runs, logs) no va a git
├── requirements.txt         ← versiones de las librerías (la vía recomendada es Docker)
└── mlruns/                  ← base de datos y artefactos de MLflow (no va a git)
```

`data/`, el contenido de `models/` (salvo los notebooks `.ipynb`), `mlruns/` y los pesos `*.pt` no se suben a git (ver `.gitignore`).
