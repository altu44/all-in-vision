# Comparación de enfoques: YOLO frente a DETR

La rúbrica pide una investigación breve que compare dos enfoques. Comparamos **YOLO** (el que usamos) con la familia **DETR** (detección con *transformers*), que es la alternativa moderna más conocida.

## 1. Cómo funciona cada uno

| | YOLO (YOLO26n, el nuestro) | DETR / RT-DETR |
|---|---|---|
| **Idea** | Red convolucional de una sola pasada: divide la imagen en una rejilla y en cada zona predice cajas y clases | Un *transformer* recibe las características de la imagen y un número fijo de "consultas" (*object queries*); cada consulta devuelve como mucho un objeto |
| **Cajas duplicadas** | Predice muchas cajas por objeto y las filtra con NMS (por defecto, por clase). YOLO26 tiene además una cabeza opcional sin NMS (`nms=False`) | No necesita NMS: en el entrenamiento cada objeto se empareja con una sola consulta (emparejamiento húngaro) |
| **Origen** | Familia YOLO (Ultralytics, 2026 para YOLO26) | DETR: Carion et al., *End-to-End Object Detection with Transformers*, ECCV 2020. RT-DETR: Zhao et al., *DETRs Beat YOLOs on Real-time Object Detection*, CVPR 2024 |
| **En Ultralytics** | `YOLO("yolo26n.pt")` | `RTDETR("rtdetr-l.pt")`: misma API para entrenar, validar y predecir |

El DETR original necesitaba entrenamientos muy largos (cientos de épocas en COCO) y rendía peor con objetos pequeños. **RT-DETR** corrige las dos cosas con un codificador híbrido multiescala y está pensado para tiempo real **en GPU** (114 FPS en una T4, según la documentación de Ultralytics).

## 2. Medida en nuestra máquina

Ambos modelos preentrenados en COCO, con la misma foto de val_propia (`s04_001`), a 640 px, en CPU. Script: `models/pruebas/medir_detr.py`. Se ha medido el 2026-12-12 con un entrenamiento en marcha en la misma CPU, así que los tiempos sirven **para comparar** entre ellos, no como valores absolutos.

| Modelo | Parámetros | Cálculo (GFLOPs a 640) | Tiempo por imagen (mediana de 5) | FPS aprox. |
|---|---|---|---|---|
| YOLO26n | 2,6 M | 6,2 | 71 ms | ~14 |
| RT-DETR-l | 33,0 M | 110,2 | 654 ms | ~1,5 |

RT-DETR-l es unas **13 veces más grande**, hace unas **18 veces más cálculo** y es unas **9 veces más lento** en CPU.

## 3. Qué significa para nuestro problema

| Criterio | Ventaja | Por qué |
|---|---|---|
| **Vídeo en tiempo real en un móvil o en CPU** | **YOLO** | Con ~1,5 FPS, RT-DETR no puede seguir una partida. YOLO26n se puede exportar a formatos de móvil (TFLite, CoreML) |
| **Objetos pequeños** (las esquinas son ~3 % del ancho de la imagen) | YOLO / RT-DETR | El DETR original falla con objetos pequeños; RT-DETR lo mejora con su codificador multiescala |
| **Cajas duplicadas o con dos clases en la misma esquina** | DETR (en teoría) | Al no tener NMS, cada consulta da un solo objeto. Aun así puede confundir clases parecidas: eso no lo arregla la arquitectura |
| **Coste de entrenar sin GPU** | **YOLO** | Una época de YOLO26n nos cuesta ~25 min en CPU. RT-DETR-l, con ~18 veces más cálculo, se iría a varias horas por época. En GPU (Colab) sí sería viable, pero no lo hemos medido |
| **Precisión en COCO** | RT-DETR-l (53,0 AP) frente a YOLO26n (40,1 mAP) | No es una comparación justa: RT-DETR-l es un modelo grande y YOLO26n el más pequeño. Ultralytics da 40,1-56,9 mAP para los cinco tamaños de YOLO26 |

## 4. Decisión

Nos quedamos con **YOLO26n**. La entrada es vídeo en tiempo real y no tenemos GPU, y en esas condiciones RT-DETR es unas 9 veces más lento sin una ventaja clara para nuestro error principal (confundir cartas parecidas), que depende sobre todo de los datos. Lo dejamos como **trabajo futuro**: entrenar RT-DETR en GPU con el mismo `configs/data.yaml` y compararlo en val_propia con la misma métrica.

## Fuentes

- Documentación de Ultralytics: [RT-DETR](https://docs.ultralytics.com/models/rtdetr/), [YOLO26](https://docs.ultralytics.com/models/yolo26/) y [detección extremo a extremo sin NMS](https://docs.ultralytics.com/guides/end2end-detection/).
- N. Carion et al., *End-to-End Object Detection with Transformers*, ECCV 2020. [arXiv:2005.12872](https://arxiv.org/abs/2005.12872)
- Y. Zhao et al., *DETRs Beat YOLOs on Real-time Object Detection*, CVPR 2024. [arXiv:2304.08069](https://arxiv.org/abs/2304.08069)
