# All-In Vision

**YOLO · Visión Artificial · CEBANC**

Detección de cartas de baraja francesa (52 clases) con YOLO, más una capa de lógica de póker (probabilidad de ganar con Monte Carlo) y blackjack (suma de la mano).

Proyecto de la tarea **YOLO (SAA, Unidad 5)** de la Especialización en IA y Big Data. Autores: Julen Altuna y Daniel.

## Idea

Cada jugador hace con el móvil una foto de su mano y otra de las cartas comunes. YOLO detecta qué cartas hay y una lógica aparte, sin YOLO, calcula el resultado:

- **Póker:** probabilidad de ganar de cada mano por simulación Monte Carlo. La fase (flop, turn, river) se deduce del número de cartas comunitarias.
- **Blackjack:** suma de la mano.
- **Resultado dudoso:** una baraja no tiene cartas repetidas. Si una carta sale dos veces o con poca confianza, la app pide otra foto.

YOLO solo hace la visión. Las probabilidades y la estrategia son código aparte.

## Estado

| Parte | Estado |
| --- | --- |
| Hello World con YOLO preentrenado | ✅ Hecho: `notebooks/01_hello_world.ipynb` |
| Entorno reproducible (Docker + Jupyter) | ✅ Hecho |
| Dataset (Roboflow Universe + fotos propias como test) | ⏳ Pendiente |
| Entrenamiento: baseline y mejora con MLflow | ⏳ Pendiente |
| Comparación YOLO frente a DETR | ⏳ Pendiente |
| Lógica de póker y blackjack | ⏳ Pendiente |

## Cómo ejecutarlo

### Opción A: Docker con Jupyter (local)

Requisito: [Docker Desktop](https://www.docker.com/products/docker-desktop/).

```bash
git clone https://github.com/altu44/all-in-vision.git
cd all-in-vision
docker compose up -d --build     # construye la imagen (la primera vez tarda) y arranca Jupyter
docker compose logs jupyter      # copia la URL http://127.0.0.1:8888/lab?token=...
```

Abre la URL en el navegador y entra en `notebooks/`. Para apagarlo: `docker compose down`.

- La imagen parte de `ultralytics/ultralytics:8.4.230-cpu` (versión fija) y añade JupyterLab y pandas.
- Jupyter solo escucha en `127.0.0.1`, así que no es accesible desde otros equipos de la red.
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

## Estructura

```
all-in-vision/
├── Dockerfile               ← imagen con Ultralytics + JupyterLab
├── docker-compose.yml       ← arranca Jupyter en 127.0.0.1:8888
├── notebooks/
│   └── 01_hello_world.ipynb
├── reports/hello_world/     ← evidencias del Hello World (CSV, JSON, imágenes con cajas)
├── data/                    ← imágenes de entrada (no va a git)
└── models/                  ← pesos .pt, se descargan solos (no va a git)
```

`data/`, `models/`, `mlruns/` y los pesos `*.pt` no se suben a git (ver `.gitignore`).
