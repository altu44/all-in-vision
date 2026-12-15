# Informe técnico: All-In Vision

**Detección de cartas con YOLO para póker y blackjack**
Julen Altuna Torres y Daniel Magariño Baranda · Especialización en IA y Big Data · SAA, Unidad 5 · CEBANC · Diciembre de 2026

---

## 1. Introducción

### 1.1 Problema
En una partida de póker o blackjack, saber qué probabilidad tienes de ganar, o qué jugada es la correcta, exige calcular rápido con muchas cartas a la vista. All-In Vision lo hace por ti: apuntas con el móvil a la mesa, un detector reconoce las cartas y una lógica aparte te dice tu probabilidad y la jugada recomendada.

### 1.2 Enfoque
- **Visión (YOLO):** detecta las 52 cartas de la baraja francesa. Cada esquina visible de una carta es un objeto.
- **Lógica (código aparte, sin IA):** reglas de la baraja para descartar detecciones imposibles, probabilidad de ganar en póker por Monte Carlo, y estrategia básica y cuenta Hi-Lo en blackjack.

### 1.3 Cambio respecto a la propuesta inicial
La propuesta inicial era una **foto estática**, y el vídeo en directo quedaba fuera de la primera versión. Tras la sugerencia del profesor de que el proyecto era "pobre", decidimos que la entrada sea **vídeo en tiempo real** de la cámara del móvil. Eso añade dos retos: la velocidad (FPS) y la estabilidad de la salida entre fotogramas (apartado 8.4).

## 2. Hello World
*Evidencias: `notebooks/01_hello_world.ipynb`, `reports/hello_world/` (CSV, JSON e imágenes con cajas).*

- **Modelo:** `yolo26n.pt` preentrenado en COCO (80 clases, ninguna es "carta").
- **Imágenes:** el lote común de clase (`bus.jpg` y `zidane.jpg`) y 3 propias: una sencilla, una difícil y una sin objetos de las clases evaluadas.
- **Umbrales:** 0,25 y 0,50.

| Imagen | Umbral | Clase detectada | Confianza |
|---|---|---|---|
| 02_dificil.jpg | 0,25 | cup | 0,615 |
| 02_dificil.jpg | 0,25 | book | 0,469 |
| 02_dificil.jpg | 0,50 | cup | 0,615 |
| 03_sin_objetos.jpg | 0,25 / 0,50 | (sin detecciones) | |

**Fallo real explicado:** la reina de picas se detecta como *book* (0,47), un falso positivo que desaparece con el umbral 0,50. El modelo no conoce la clase "carta" y la confunde con el objeto rectangular más parecido. **Conclusión:** hay que entrenarlo con un dataset de cartas, y el umbral alto reduce falsos positivos a costa de perder detecciones.

<figure class="doble">
<img src="../reports/hello_world/propias_conf0.25/02_dificil.jpg" alt="Escena difícil con umbral 0,25">
<img src="../reports/hello_world/propias_conf0.5/02_dificil.jpg" alt="Escena difícil con umbral 0,50">
<figcaption>Escena difícil: con umbral 0,25 (izquierda) la reina de picas sale como <em>book</em> (0,47); con 0,50 (derecha) solo queda la taza.</figcaption>
</figure>

## 3. Definiciones previas
*Decididas antes de entrenar, el 2026-12-10. Detalle: `docs/definiciones.md`.*

| Definición | Valor |
|---|---|
| **Entrada** | Vídeo en tiempo real de la cámara del móvil, analizado fotograma a fotograma |
| **Objetivo** | Detectar qué cartas hay (52 clases) y dónde están, para calcular la mano en póker y la suma en blackjack |
| **Condiciones** | Luz de interior normal, cartas solapadas en parte, cámara algo inclinada. Fuera del alcance: contar fichas |
| **Decisión del usuario** | Póker: probabilidad de ganar y apuesta recomendada. Blackjack: pedir, plantarse, doblar o separar |
| **Error de mayor impacto** | Confundir una carta con otra, sobre todo **6↔9**: da un cálculo equivocado con total seguridad. No detectar una carta es menos grave, porque se nota |
| **Medida de éxito** | ≥ 80 % de las 84 fotos del test con **todas** las cartas bien y **ninguna** con la clase equivocada. Además: mAP50, precisión, recall, confusiones 6↔9 y FPS (mínimo 3) |

## 4. Comparación de enfoques: YOLO frente a DETR
*Detalle: `docs/comparacion_yolo_detr.md`.*

- **YOLO** es una red convolucional de una sola pasada que filtra las cajas duplicadas con NMS. **DETR** usa un *transformer* con "consultas" que devuelven un objeto cada una, sin NMS. **RT-DETR** es su versión para tiempo real en GPU.
- **Medida en nuestra CPU** (modelos preentrenados, 640 px): YOLO26n, 2,6 M parámetros, 6,2 GFLOPs y **71 ms por imagen**; RT-DETR-l, 33,0 M parámetros, 110,2 GFLOPs y **654 ms por imagen** (unas 9 veces más lento).
- **Decisión:** YOLO26n, porque la entrada es vídeo en tiempo real y no tenemos GPU. RT-DETR queda como trabajo futuro, entrenado en GPU.

## 5. Datos
*Detalle: `docs/ficha_dataset.md`.*

### 5.1 Dataset público
**Playing Cards v3** (Augmented Startups, Roboflow Universe, dominio público): 10.100 imágenes sintéticas de 720 × 720, 52 clases, siempre 3 cartas en abanico, 4 cajas por imagen. Elegimos la v3 y no la v4 porque la v4 trae **volteos en espejo**, y una carta reflejada no existe. Lo revisamos: no tiene imágenes sin etiquetas, cajas fuera de rango ni imágenes repetidas entre particiones.

### 5.2 Fotos propias
- **Recogida:** 108 fotos y fotogramas hechos con el móvil el 2026-12-09, en 4 sesiones (s01-s04) con dos barajas: la de Julen (Fournier) y la de Dani.
- **Preparación** (antes de subirlas a Roboflow):
  1. renombrado `sXX_NNN.jpg` con tabla de procedencia;
  2. **GPS borrado** del EXIF en 34 fotos, sin recomprimir (comprobado píxel a píxel);
  3. 19 fotogramas sacados de vídeo en s04, uno cada ~2,75 s, eligiendo el más nítido de ±0,5 s con la varianza del Laplaciano;
  4. 3 vídeos duplicados y 2 PDF descartados;
  5. la única foto con personas identificables (`s01_001`), excluida.
  Quedan **107 fotos etiquetadas**.
- **Etiquetado** en Roboflow con las mismas reglas que el dataset público: **una caja por esquina visible**, ajustada al índice; si la esquina no se puede leer, no se etiqueta; las clases se eligen de la lista. Control de calidad: se corrigieron las clases erróneas `0` y `Q D`, y un polígono se convirtió en caja. Etiquetaron la mitad de las fotos cada uno (Julen y Dani).
- **Corrección:** la primera exportación de Roboflow estiraba las fotos a 512 × 512. Se volvió a exportar sin *Resize*.

<figure>
<img src="../reports/figures/ejemplos_por_clase.png" alt="Ejemplos por clase">
<figcaption>Ejemplos de esquinas etiquetadas por clase en nuestras fotos.</figcaption>
</figure>

### 5.3 Particiones agrupadas por sesión
Cada sesión va entera a un solo conjunto, para que fotos casi iguales no queden repartidas entre ellos (fuga de datos).

| Conjunto | Contenido | Imágenes | Uso |
|---|---|---|---|
| train | dataset público | 7.070 | entrenar |
| val pública | dataset público | 2.020 | seguimiento del entrenamiento (se satura: mAP50 0,99 en la época 6) |
| val pública aumentada | 1 variante por imagen de val | 2.020 | confirmar la elección |
| **val propia** | sesión s04 (23 originales y 270 variantes) | 293 | **elegir modelo** |
| **test** | sesiones s01-s03 (84 originales y 1.384 variantes) | 1.468 | **examen final, una sola vez** |

Las variantes (giro, escala, perspectiva, luz, gamma, desenfoque, ruido, JPEG, sombra; **sin espejo**) se generan con `src/aumentar_test.py` (semilla 42). La métrica principal usa solo las fotos originales; las variantes miden la robustez.

### 5.4 Permisos y privacidad
Dataset público en dominio público. Fotos propias de uso académico, fuera de GitHub (`data/` en `.gitignore`), sin GPS y sin personas identificables.

## 6. Entrenamiento y experimentos
*Evidencias: `notebooks/02_entrenamiento.ipynb`, MLflow (experimento `all-in-vision`), `reports/entrenamiento/`.*

- **Entorno reproducible:** Docker con Ultralytics 8.4.230 (CPU), JupyterLab y MLflow. El mismo notebook funciona en Colab.
- **Modelo:** `yolo26n.pt` ajustado a 52 clases, 30 épocas, `imgsz=640`, semilla 42, **sin volteos** (`fliplr=0`, `flipud=0`). Unos 25 minutos por época en CPU.
- **Criterio de elección:** 1) mAP50-95 en la val propia; 2) mAP50-95 en la val pública aumentada; 3) FPS.

### 6.1 Baseline

| Conjunto | Precisión | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Val pública | 0,997 | 0,997 | 0,9999 | 0,959 |
| Val propia (evaluada a 640) | 0,076 | 0,328 | 0,113 | 0,038 |
| Val propia (evaluada a 960) | 0,621 | 0,468 | 0,481 | 0,179 |
| Val pública aumentada (evaluada a 960) | 0,969 | 0,955 | 0,984 | 0,765 |

**Hallazgo: salto de dominio.** El modelo es casi perfecto en el dataset público y muy malo con nuestras fotos. No es un fallo de etiquetas: el modelo confunde cartas parecidas (AH→AD, 3D→2D) y solo encuentra 74 de 147 cajas. Nuestras fotos son de 720 × 1280 y, a 640 px, las esquinas quedan mucho más pequeñas que en el dataset público. **Solo con evaluarlas a 960 px, el mAP50-95 se multiplica casi por 5** (0,038 → 0,179).

### 6.2 Mejora 1: aumento de escala
Es igual que el baseline, cambiando **solo** `scale` de 0,5 a 0,9 (zoom aleatorio del 10 % al 190 %), para que el modelo vea también cartas pequeñas. Se evalúa a 960 px. El entrenamiento se cortó tras la época 11 y se reanudó en el mismo run de MLflow (`models/reanudar_baseline.py`).

| Conjunto (a 960) | Baseline mAP50-95 | Mejora 1 mAP50-95 |
|---|---|---|
| Val propia (293 imágenes) | 0,179 | **0,194** |
| Val propia, solo originales (23) | 0,276 | **0,283** |
| Val pública aumentada | 0,765 | **0,774** |
| Val pública (a 640) | **0,959** | 0,949 |

*Datos: `reports/entrenamiento/mejora1_escala_val*.csv` y runs `baseline_validacion_960` y `mejora1_escala_validacion_960` de MLflow.*

**Elección: mejora 1.** Con el criterio fijado antes de entrenar (primero mAP50-95 en la val propia, después en la val pública aumentada), la mejora 1 gana en los dos. La subida es pequeña (+0,015, un 8 % relativo): ver cartas más pequeñas ayuda, pero no cierra el salto de dominio. Baja un poco en la val pública sin aumentar, algo esperable porque se ajusta menos a ese dataset concreto.

<figure>
<img src="../reports/figures/mlflow_comparar.png" alt="Comparación de runs en MLflow">
<figcaption>MLflow: comparación de la validación a 960 del baseline y de la mejora 1.</figcaption>
</figure>

### 6.3 Medida del caso de uso
*Código: `src/caso_de_uso.py`. Datos: `reports/entrenamiento/caso_uso_{baseline,mejora1}_val_propia_orig_resumen.csv`.*

El mAP mide cajas, pero lo que le importa al jugador es la **foto entera**. `src/caso_de_uso.py` pasa cada foto por el modelo y clasifica el resultado en tres casos, sin reglas y con las reglas R1-R4:
- **Foto totalmente correcta:** salen todas las cartas y ninguna con la clase equivocada.
- **Abstención ("vuelve a enfocar"):** las reglas detectan una contradicción y la app no recomienda nada.
- **Error silencioso:** la app responde con seguridad pero con cartas mal. Es el error de mayor impacto de las definiciones previas.

Baseline en la val propia, 23 fotos originales (umbral 0,25):

| Métrica | Sin reglas | Con reglas |
|---|---|---|
| Fotos totalmente correctas | 0 % (0/23) | 0 % (0/23) |
| Abstenciones ("vuelve a enfocar") | 0 % | 69,6 % (16/23) |
| Errores silenciosos | 100 % (23/23) | 30,4 % (7/23) |

Hay además 5 confusiones 6↔9 y 42 cajas con clase equivocada en la misma esquina. Con las 293 imágenes (originales y variantes) el resultado es parecido: correctas 1,4 % sin reglas y 0,3 % con reglas; abstenciones 61,1 % (179/293); errores silenciosos 98,6 % sin reglas y 38,6 % (113/293) con reglas.

**Ejemplo (error silencioso):** en `s04_001` las cartas reales son 4C 4D 7C JC QH y el baseline predice 5C 7D QD. Son clases plausibles, ninguna regla salta y la app respondería con seguridad sobre una mano que no es la real.

**Conclusión:** las reglas bajan los errores silenciosos del 100 % al 30 %, pero **no suben las fotos correctas**: convierten errores en abstenciones. El problema de fondo es el salto de dominio (apartado 6.1), no la lógica.

**Mejora 1 (mismas 23 fotos, umbral 0,25):**

| Métrica (con reglas) | Baseline | Mejora 1 |
|---|---|---|
| Fotos totalmente correctas | 0 % | 0 % |
| Abstenciones | 69,6 % (16/23) | 60,9 % (14/23) |
| Errores silenciosos | **30,4 % (7/23)** | 39,1 % (9/23) |

En las 293 imágenes, la mejora 1 acierta 5 fotos sin reglas (1,7 %) frente a 4 del baseline, pero también sube los errores silenciosos con reglas (43,0 % frente a 38,6 %). **El mAP sube y el caso de uso empeora:** la mejora 1 está más segura de sí misma, así que salta menos veces una regla y la app responde más, pero no acierta más. Es la razón de medir el caso de uso además del mAP. Se mantiene la mejora 1 como modelo de partida, porque así lo fijaba el criterio, y la mejora 2 se compara también con esta tabla.

### 6.4 Curva "callar o equivocarse"
*Código: `src/graficar_barrido.py`. Datos: `reports/entrenamiento/caso_uso_{baseline,mejora1,mejora2,mejora5}_val_propia_orig_barrido.csv`.*

Se repite la medida anterior (23 originales, con reglas) variando el umbral de confianza de YOLO.

<figure>
<img src="../reports/figures/curva_callar_equivocarse.png" alt="Curva callar o equivocarse">
<figcaption>Baseline (continua), mejora 2 (discontinua) y mejora 5, la elegida (punteada), en la val propia (23 originales): según el umbral, la app se calla (abstención) o responde mal (error silencioso).</figcaption>
</figure>

| Umbral | Abstenciones | Errores silenciosos | Fotos correctas |
|---|---|---|---|
| 0,05 | 100 % | 0 % | 0 |
| 0,25 | 69,6 % | 30,4 % | 0 |
| 0,50 | 17,4 % | 82,6 % | 0 |
| 0,75 | 0 % | 100 % | 0 |

- **Umbral bajo:** YOLO deja pasar cajas dudosas, las reglas detectan contradicciones y la app se calla.
- **Umbral alto:** esas cajas se filtran, no hay contradicciones y la app responde con seguridad aunque falle.
- **Fotos correctas: 0 en todos los umbrales** salvo 1 foto (de 23) entre 0,30 y 0,40 solo sin reglas. Ningún umbral arregla el modelo: el umbral solo cambia *cómo* falla.
- **Mejora 1:** su curva de errores está por encima de la del baseline en los umbrales bajos (hasta 0,35) y por debajo en los altos. Tampoco consigue ninguna foto correcta con reglas.
- **Mejora 5:** las fotos correctas casi no dependen del umbral (6-9 de 23 entre 0,20 y 0,70), pero los errores silenciosos suben con él. Con 0,20 habrían bajado del 21,7 % al 13,0 % a cambio de una foto correcta menos; el umbral 0,25 se fijó antes del test y no se cambia después de verlo.

### 6.5 Mejora 2: fotos reales nuevas
*Código: `notebooks/03_mejora2_colab.ipynb` (Colab, GPU T4) y `src/preparar_mejora2.py`. Datos: `reports/entrenamiento/mejora2_fotos_reales_val*.csv`, `caso_uso_mejora2_val_propia_orig_resumen.csv` y `fps_formatos_mejora2.csv`.*

Ataca el salto de dominio directamente. Parte de los pesos de la mejora 1 y se ajusta 20 épocas a 640 px con el dataset sintético **más 126 fotos reales nuevas** (sesiones s05-s10, otros fondos y luces; Roboflow `all-in-vision-propia` v4). Cada foto real se repite 5 veces para que pese frente a las ~7070 sintéticas. Las sesiones s01-s04 (val propia y test) **nunca** entran en el entrenamiento: `preparar_mejora2.py` las descarta y tiene una prueba que lo comprueba.

| Conjunto (a 960) | Mejora 1 mAP50-95 | Mejora 2 mAP50-95 |
|---|---|---|
| Val propia (293 imágenes) | 0,194 | **0,350** |
| Val propia, solo originales (23) | 0,283 | **0,436** |
| Val pública aumentada | 0,774 | **0,788** |
| Val pública | 0,949 | **0,958** |

**Caso de uso (23 originales, umbral 0,25, con reglas):**

| Métrica | Baseline | Mejora 1 | Mejora 2 |
|---|---|---|---|
| Fotos totalmente correctas | 0 | 0 | **2 (8,7 %)** |
| Abstenciones | 69,6 % | 60,9 % | 78,3 % |
| Errores silenciosos | 30,4 % | 39,1 % | **13,0 %** |
| Confusiones 6↔9 (cajas) | 5 | 4 | **0** |

**FPS (CPU, 960 px):** PyTorch 64,7 ms (15,5 FPS), ONNX 14,1 FPS y OpenVINO 10,5 FPS, con el mismo mAP. Sigue ganando PyTorch.

**Elección: mejora 2** (después superada por la mejora 3, apartado 6.7). Gana en los dos primeros criterios (val propia +0,156, casi el doble; val pública aumentada +0,014) y no pierde velocidad. Además es la primera que acierta fotos enteras y **reduce los errores silenciosos a menos de la mitad**. Las abstenciones suben: el modelo se equivoca menos sin avisar y, cuando duda, la app lo dice. Es lo que queríamos según las definiciones previas.

### 6.6 Experimentos descartados
Cuatro ideas que no se quedan. Las dos primeras (R5 y TTA) se midieron sobre la mejora 2 y las dos últimas (giros y 1280 px) sobre la mejora 3 (apartado 6.7), siempre en las 23 originales de la val propia (umbral 0,25).

| Variante | Correctas | Errores silenciosos | Abstenciones | mAP50-95 (23 orig.) | FPS (PyTorch) |
|---|---|---|---|---|---|
| **Mejora 2** | **2/23** | **13,0 %** | **78,3 %** | **0,436** | **16,1** |
| + regla R5 (esquinas) | 2/23 | 13,0 % | 78,3 % | 0,436 | 16,1 |
| + TTA | 0/23 | 0 % | 100 % | 0,422 | 7,3 |

*Datos: `reports/entrenamiento/caso_uso_mejora2_{esquinas,sin_esquinas,tta_esquinas,tta_sin_esquinas}_resumen.csv` y `fps_tta_mejora2.csv` (16 medidas por variante).*

- **R5, "esquina contradictoria"** (`cartas.limpiar(esquinas=True)`). En las pruebas vimos que a veces una esquina de una carta se lee bien (AC, confianza alta) y la opuesta mal (4C, confianza baja), y salen dos cartas. R5 junta esas dos esquinas y se queda con la clara. Solo lo hace si se cumplen tres condiciones: una esquina tiene confianza ≥ 0,70, la otra < 0,50, y las dos están a la distancia de esquinas opuestas, medida en la propia foto con las cartas que sí tienen sus dos esquinas iguales (±25 %). Se activó en 3 fotos: en 2 quitó una lectura falsa (KH y 2D), pero en `s04_001` **quitó la QH, que es una carta real**. Las cifras no cambian porque esas fotos ya tenían otros avisos, pero en otra foto ese fallo sería un error silencioso. Por eso se deja **desactivada** por defecto. El código y sus 5 pruebas se conservan, y se puede medir con `caso_de_uso.py --esquinas`.
- **TTA** (test-time augmentation, `augment=True`: el modelo mira la foto a varias escalas y combina las cajas). Salen más cajas duplicadas y contradictorias, la app se abstiene en todas las fotos, el mAP baja (0,436 → 0,422) y la velocidad cae a menos de la mitad (16,1 → 7,3 FPS). Se descarta.

**Conclusión:** las abstenciones vienen de cajas contradictorias del modelo (R1, R3 y 6/9 dudoso), no de las reglas. Para bajarlas hay que mejorar el modelo.

**Mejora 4 y 1280 px, medidas frente a la mejora 3** (960 px, umbral 0,25, con reglas):

| Variante | mAP50-95 val propia (293) | mAP50-95 23 orig. | mAP50-95 val pública aum. | Correctas | Abstenciones | Errores silenciosos | FPS (PyTorch) |
|---|---|---|---|---|---|---|---|
| **Mejora 3 (960 px)** | **0,362** | 0,433 | **0,793** | 5/23 | 65,2 % | **13,0 %** | **15,8** |
| Mejora 4 (giros ±10° y perspectiva) | 0,340 | 0,389 | 0,755 | 2/23 | 65,2 % | 26,1 % | 14,8 * |
| Mejora 3 predicha a 1280 px | 0,365 | 0,446 | 0,791 | 6/23 | 39,1 % | 34,8 % | 10,6 |

*\* medido con la CPU compartida con otra tarea.* *Datos: `reports/entrenamiento/caso_uso_mejora{3,4}_val_propia_orig_resumen.csv`, `caso_uso_mejora3_1280_val_propia_orig_resumen.csv`, `mejora4_giros_val_elegir_960.csv`, `mejora3_960_val_elegir_1280.csv` y `fps_formatos_mejora{3,4}.csv`; notebook `notebooks/05_mejora4_colab.ipynb`.*

- **Mejora 4: giros y perspectiva.** Ajuste fino desde la mejora 3 añadiendo giros de ±10° y perspectiva 0,0005 en el aumento, para que el modelo viera cartas inclinadas. Empeora en todo: val propia 0,362 → 0,340, 23 originales 0,433 → 0,389 y val pública aumentada 0,793 → 0,755. En la val pública sin aumentar baja de 0,950 a 0,793 **con el mismo mAP50 (0,9998)**: encuentra las cartas igual, pero con **cajas más holgadas**. Explicación probable: al girar una imagen, Ultralytics gira también la caja y la vuelve a enderezar, y queda más grande que la esquina real; el modelo aprende entonces cajas grandes, y el mAP50-95 (que exige cajas ajustadas) cae. En el caso de uso acierta 2 fotos de 23 (frente a 5) y los errores silenciosos suben al 26,1 %. **Lección:** un aumento geométrico no es gratis cuando el objeto que se detecta es pequeño y la caja es ajustada. Se descarta y la mejora 5 evita giros y perspectiva.
- **1280 px sin reentrenar.** Se predice con la mejora 3 a 1280 px por si ver las esquinas más grandes ayudaba. El mAP queda en empate (val propia 0,365 frente a 0,362; 23 originales 0,446 frente a 0,433; val pública aumentada 0,791 frente a 0,793) y la velocidad cae de 15,8 a 10,6 FPS. En el caso de uso la app se calla menos (abstenciones del 65,2 % al 39,1 %) y acierta una foto más (6/23), pero **se equivoca sin avisar casi el triple** (errores silenciosos del 13,0 % al 34,8 %). Como el error de mayor impacto es el silencioso (apartado 3), no compensa. **Lección:** más resolución al predecir no es lo mismo que entrenar con ella; se descarta y se queda 960 px.

### 6.7 Mejora 3: entrenar a 960 px
*Código: `notebooks/04_mejora3_colab.ipynb`. Datos: `reports/entrenamiento/mejora3_960_val_elegir_960.csv`, `caso_uso_mejora3_val_propia_orig_resumen.csv` y `fps_formatos_mejora3.csv`.*

La app y la evaluación predicen a 960 px, pero los modelos se entrenan a 640, y las esquinas de las cartas son pequeñas. La mejora 3 parte de la mejora 2 y la ajusta 10 épocas **a 960 px**, con los mismos datos (v4). Solo cambia la resolución y el tamaño del lote, que se ajusta solo a la memoria de la GPU.

| Conjunto (a 960) | Mejora 2 mAP50-95 | Mejora 3 mAP50-95 |
|---|---|---|
| Val propia (293 imágenes) | 0,350 | **0,362** |
| Val propia, solo originales (23) | 0,436 | 0,433 |
| Val pública aumentada | 0,788 | **0,793** |
| Val pública | 0,958 | 0,950 |

**Caso de uso (23 originales, umbral 0,25, con reglas):** 5 fotos totalmente correctas (frente a 2 de la mejora 2), 65,2 % de abstenciones (15/23) y **13,0 % de errores silenciosos** (3/23). **Velocidad:** 15,8 FPS en PyTorch (CPU, 960 px).

**Elección: mejora 3** (después superada por la mejora 5, apartado 6.8). Con el criterio fijado antes de entrenar gana en los dos primeros puntos (val propia 0,350 → 0,362 y val pública aumentada 0,788 → 0,793) y mantiene la velocidad. La subida es pequeña, pero en el caso de uso pasa de 2 a 5 fotos correctas sin subir los errores silenciosos. Sigue lejos del objetivo del 80 % de fotos correctas. La mejora 5 parte de ella.

### 6.8 Mejora 5 (elegida): aumento de las fotos propias
*Código: `notebooks/06_mejora5_colab.ipynb` y `src/aumentar_test.py --sin-giros`. Datos: `reports/entrenamiento/mejora5_aumento_val_elegir_960.csv`, `caso_uso_mejora5_val_propia_orig_resumen.csv` y `fps_formatos_mejora5.csv`; evaluación en `models/02_evaluar_mejora5.ipynb`.*

En la mejora 2 cada foto propia se repetía 5 veces **idéntica**, así que el modelo veía las mismas fotos una y otra vez. La mejora 5 parte de la mejora 3 y se ajusta 10 épocas a 960 px, pero cambia esas 5 copias por **la original más 20 variantes generadas antes de entrenar** (desenfoque, ruido, compresión JPEG, sombras, gamma, brillo y contraste, tono, escala y traslación). Se generan con `src/aumentar_test.py --sin-giros`, **sin rotación ni perspectiva**, por la lección de la mejora 4 (apartado 6.6). Con esto las fotos propias pasan del **8,2 %** del entrenamiento (126 × 5 = 630 frente a 7070 públicas) al **27,2 %** (126 × 21 = 2646). Las sesiones s01-s04 siguen fuera, con una comprobación (`assert`) en el notebook. Se entrena en Colab con otra cuenta, porque se agotó la cuota de GPU de la primera.

| Conjunto (a 960) | Mejora 3 | Mejora 5 |
|---|---|---|
| Val propia (293 imágenes) mAP50-95 | 0,362 | **0,370** |
| Val propia, 23 originales, mAP50-95 | 0,433 | **0,434** |
| Val pública aumentada mAP50-95 | 0,793 | **0,795** |
| Val pública mAP50-95 | **0,950** | 0,947 |
| Caso de uso: fotos correctas / abstenciones / errores silenciosos | 5/23 · 65,2 % · **13,0 %** | **7/23 · 47,8 %** · 21,7 % |
| FPS (PyTorch, medidas una detrás de otra) | 10,0 | 9,9 |

Los FPS de esta tabla son más bajos que los 15,8 del apartado 8 porque el portátil iba más lento ese día. Por eso se midieron los dos modelos seguidos, en las mismas condiciones. Tienen la misma arquitectura y van igual de rápidos.

**Elección: mejora 5.** Con el criterio fijado antes de entrenar, gana en los dos primeros puntos (val propia 0,362 → 0,370 y val pública aumentada 0,793 → 0,795) y empata en velocidad. La subida es pequeña, pero es mayor que el empate de la prueba a 1280 px (+0,003). En el caso de uso se arriesga más: acierta 2 fotos más (7/23) y se calla menos (abstenciones del 65,2 % al 47,8 %), pero **se equivoca sin avisar en 2 fotos más** (errores silenciosos del 13,0 % al 21,7 %). Con 23 fotos, 2 fotos son poca muestra, y cambiar de criterio después de ver los resultados sería ajustarlo a lo que queremos. Nos quedamos con la mejora 5, que es la que pasa al test, y dejamos anotado este coste.

**¿Es bueno un mAP50-95 de 0,37?** No hay una cifra universal: depende del problema y del tamaño de los objetos. Como referencia, en COCO (80 clases de fotos reales) el YOLO26n que usamos da 0,409 y el modelo más grande de la familia, YOLO26x, 0,575 ([documentación de Ultralytics](https://docs.ultralytics.com/models/yolo26)). En un dataset propio de un solo dominio suele tomarse más de 0,5 como bueno y más de 0,7 como muy bueno, aunque es una costumbre y no un estándar. Nuestro modelo da 0,947 en la val pública y 0,795 en la pública aumentada, pero 0,370 en nuestras fotos. Ahí su **mAP50 es 0,809**: encuentra las cartas y acierta la clase, pero las cajas no encajan al milímetro. Detectamos **esquinas de carta**, que en una foto de móvil miden pocos píxeles, así que un desvío pequeño baja mucho el solape (IoU) y el mAP50-95 lo castiga en los umbrales altos (hasta 0,95). Para jugar importa la clase, no la caja exacta. Por eso usamos el mAP50-95 para **comparar modelos entre sí** y medimos lo que importa al usuario con el caso de uso (fotos correctas y errores silenciosos).

## 7. Evaluación en el test reservado
*Código: `models/03_test_final.ipynb` (ejecutado una sola vez, con `NOMBRE_RUN=mejora5_aumento` e `IMGSZ_EVAL=960`) y `src/caso_de_uso.py`. Datos: `reports/entrenamiento/mejora5_aumento_test.csv` y `caso_uso_mejora5_test_orig_resumen.csv`; run `mejora5_aumento_test` en MLflow.*

El test son nuestras fotos de las sesiones s01-s03: no se usaron para entrenar ni para elegir modelo. Se ejecuta **una sola vez**, con el modelo elegido en validación (mejora 5, 960 px, umbral 0,25). A partir de aquí el modelo no se toca.

| Medida | Test, 84 originales | Test, 1384 variantes |
|---|---|---|
| Precisión | 0,866 | 0,831 |
| Recall | 0,823 | 0,833 |
| mAP50 / mAP50-95 | **0,894** / 0,405 | 0,839 / 0,355 |
| **Fotos totalmente correctas** (objetivo ≥ 80 %), con reglas | **51,2 %** (43/84) | — |
| Abstenciones ("vuelve a enfocar"), con reglas | 36,9 % (31/84) | — |
| **Errores silenciosos**, con reglas (sin reglas) | **11,9 %** (10/84) (47,6 %) | — |
| Confusiones 6↔9 | 0 | — |
| FPS (CPU, sin otras cargas) | 15,8 (apartado 8) | — |

El caso de uso solo se mide en las fotos originales, igual que en validación; las variantes sirven para ver la robustez del detector.

**Lectura:**
- **Generaliza.** El mAP50 en el test (0,894) es casi el de validación (0,886, apartado 6.8), así que el modelo no está ajustado a las fotos que usamos para elegir.
- **Las reglas hacen su trabajo.** Bajan los errores silenciosos del 47,6 % al 11,9 % y solo cuestan una foto correcta (de 44 a 43). La app prefiere callar a mentir, que era el objetivo del apartado 3.
- **Acierta más que en validación** (51 % frente a 30 %), aunque las fotos tienen casi las mismas cartas de media (3,9 frente a 3,8). La explicación más probable es que la validación es **una sola sesión difícil** (s04, el fondo de la silla) con 23 fotos, mientras que el test reúne 3 sesiones y 84 fotos. Por eso la cifra del test es más fiable.
- **No llega al objetivo.** El 51 % de fotos correctas queda lejos del 80 % que nos pusimos. La mitad de las fotos sigue necesitando otra toma.
- **Robustez.** Con las variantes (luz, desenfoque, giros, ruido) el mAP50-95 baja de 0,405 a 0,355: aguanta, pero pierde precisión en las cajas.

**Errores ilustrados:**

<figure class="doble">
<img src="../reports/test/error_s03_021.jpg" alt="s03_021: el 3 de tréboles se lee como 5 de tréboles">
<img src="../reports/test/error_s03_012.jpg" alt="s03_012: el 10 de tréboles compite con el 9 de tréboles y la app se calla">
<figcaption>Izquierda (s03_021): error silencioso. Derecha (s03_012): la regla R1 evita el error y pide otra foto.</figcaption>
</figure>

- **s03_021, error silencioso (izquierda).** El 3♣ se lee como **5♣ en las dos esquinas** (0,56 y 0,92). Como las dos esquinas coinciden, ninguna regla puede sospechar, y la app daría una mano equivocada. Es el error más peligroso: un 3 y un 5 pequeños, con trazos curvos parecidos, a la distancia de una foto de mesa.
- **s03_012, la regla funciona (derecha).** Una esquina del 10♣ se lee como 10♣ (0,69) y la otra como 9♣ (0,71). La regla R1 ve dos clases distintas en la misma carta, descarta una y la app dice **"vuelve a enfocar"** en vez de recomendar con una carta dudosa.
- **s03_008, caso límite (sin imagen).** El 8♠ se lee como 9♠ (0,83) en una esquina y como 8♠ en la otra, con una confianza que ronda el umbral (0,27-0,30). Según pase o no el umbral, la regla lo detecta o no: en el recuento del caso de uso cuenta como error silencioso. Muestra que un umbral fijo deja casos en el filo.

## 8. Lógica del juego y aplicación
*Detalle: `docs/logica_juego.md`. Código: `src/cartas.py`, `src/poker.py`, `src/blackjack.py`, `src/predecir.py`. Pruebas: `tests/` (unittest).*

### 8.1 Reglas de la baraja (R1-R4)
| Regla | Qué hace | Por qué |
|---|---|---|
| R1 | Si dos cajas de clase distinta se solapan, se queda la de más confianza y **avisa** | La NMS de YOLO (por defecto) es por clase y deja pasar dos clases en la misma esquina |
| R2 | Agrupa las cajas de la misma clase en una carta | Una carta tiene hasta 2 esquinas visibles |
| R3 | Avisa si una carta tiene más de 2 esquinas | Es físicamente imposible: hay una confusión |
| R4 | Avisa si sale un 6 o un 9 con confianza < 0,6 | Es el error de mayor impacto |

Hay una quinta regla, R5 ("esquina contradictoria"), que está desactivada porque en la validación quitó una carta real (apartado 6.6).

Si hay algún aviso, la app **no recomienda nada** y pide volver a enfocar. Prefiere no decir nada antes que decir algo mal.

**Límite comprobado:** si el modelo se equivoca en una sola caja con una clase plausible, ninguna regla lo detecta. Con el baseline, en la foto `s04_001` (4C, 4D, QH, 7C, JC) el modelo vio 7D, QD y 5C, y no saltó ninguna regla.

### 8.2 Póker
Texas Hold'em con una baraja. Evaluador de la mejor mano de 5 entre 7 cartas, fase deducida del número de cartas comunitarias y **probabilidad de ganar por Monte Carlo** (los empates cuentan 1/k). Comprobado con valores conocidos: AK del mismo palo gana un 67,0 % contra una mano al azar y 7-2 de distinto palo un 34,6 %. Recomendación: retirarse, pasar, igualar o subir, comparando la probabilidad con las *pot odds* y con el reparto justo 1/(rivales+1). Es una regla simple, no teoría de juegos.

### 8.3 Blackjack
Estrategia básica para 6 barajas, el crupier se planta con 17 blando, doblar con 2 cartas y tras separar, sin rendición. **Tabla contrastada con BlackjackInfo: coinciden todas las celdas.** Contador Hi-Lo con cuenta real.

**Resolución de la mano.** Cuando el crupier tiene 2 o más cartas, la app ya no recomienda una jugada: **resuelve la mano** con la regla S17 (el crupier pide con menos de 17 y se planta con 17 o más, también con 17 blando) y dice si el jugador **gana, pierde, empata** o si "el crupier debe pedir". Un blackjack natural paga 3 a 2, las manos separadas se resuelven una a una y una mano doblada paga el doble.

### 8.4 Vídeo en tiempo real
`src/predecir.py` recibe un vídeo, una foto o la webcam y hace YOLO → reglas → juego en cada fotograma. Guarda en caché el Monte Carlo (las mismas cartas se repiten muchos fotogramas) y aplica una **votación entre fotogramas**: una carta o un aviso solo cuenta si aparece en 3 de los últimos 5 fotogramas. En 40 fotogramas de un vídeo nuestro (baseline), la votación reduce los cambios de salida de 23 a 15 y los "vuelve a enfocar" de 13 a 8. A cambio, una carta nueva tarda 3 fotogramas en aparecer (~0,7 s a 4 FPS). Con `--guardar` genera el vídeo anotado de la demo.

**FPS:** con la CPU libre, la inferencia de la mejora 3 a 960 px tarda **63 ms por imagen (15,8 FPS)** en PyTorch (`fps_formatos_mejora3.csv`). El modelo elegido, la mejora 5, tiene la misma arquitectura y va igual de rápido: medidos seguidos el mismo día, 10,0 FPS la mejora 3 y 9,9 la mejora 5, con el portátil más lento (`fps_formatos_mejora5.csv`). la tabla de formatos de abajo es de la mejora 1 (69 ms, 14,5 FPS). Con la app completa (`predecir.py`, YOLO + reglas + juego + dibujar) medimos ~4 FPS, pero con un entrenamiento en marcha. Las dos cifras superan el objetivo de 3 FPS.

**Formatos de exportación:** `src/medir_formatos.py` exporta la mejora 1 y mide cada formato en CPU (Intel i7-13620H, dentro de Docker, 960 px, mediana de 69 medidas sobre la val pública) y comprueba con la validación que no pierde precisión.

| Formato | ms por imagen | FPS | Tamaño | mAP50-95 (val pública) |
|---|---|---|---|---|
| **PyTorch** | **68,8** | **14,5** | 5,5 MB | 0,948 |
| ONNX | 76,4 | 13,1 | 10,1 MB | 0,948 |
| OpenVINO | 101,7 | 9,8 | 10,2 MB | 0,948 |

*Datos: `reports/entrenamiento/fps_formatos.csv`.* Los tres formatos dan la misma precisión. En esta máquina **ningún formato exportado es más rápido que PyTorch**, aunque se esperaba lo contrario. Una explicación probable es que la versión de PyTorch del contenedor ya está muy optimizada para CPU y que OpenVINO se instaló durante la misma ejecución. Por eso nos quedamos con PyTorch. ONNX sigue siendo útil para llevar el modelo a un móvil o a otra plataforma.

### 8.5 App web, voz y marcador
*Código: `src/app.py` (interfaz) y `src/predecir.py` (`analizar_datos`, `dibujar_marcador`).*

Para la demo en directo, `src/app.py` monta una app web con **Gradio**: se sube una foto (o se usa la webcam), se elige el juego y sus opciones, y la app devuelve la imagen con las cajas, un **marcador** y la recomendación por escrito. Usa el mismo recorrido que el vídeo (YOLO → reglas R1-R4 → juego), sin votación porque es una sola foto.

<figure>
<img src="../reports/figures/app_web.png" alt="App web de All-In Vision">
<figcaption>App web con una imagen del dataset público: jugador 6♦ 8♠ (14) contra un 5♣ → plantarse, con un 46 % de riesgo de pasarse si pide.</figcaption>
</figure>

- **Interfaz "lobby de casino":** diseño oscuro con la paleta de All-In Vision y un selector de juego con tarjetas. Las opciones dependen del juego: en póker, rivales, bote y cantidad a pagar; en blackjack, "he doblado". Cada juego solo enseña sus opciones. Las fotos se limitan al 60 % de la altura de la pantalla.
- **Marcador estilo retransmisión:** franja inferior con una barra. En póker muestra la **probabilidad de ganar** (Monte Carlo); en blackjack, el **riesgo de pasarse si pides** (`blackjack.prob_pasarse`: cartas que pasan de 21 entre 13 rangos, suponiendo baraja infinita, un error pequeño con 6 barajas). En vídeo (`predecir.py --guardar`) la barra sube poco a poco hacia el valor real (25 % del camino por fotograma). Si una regla salta, la franja dice "VUELVE A ENFOCAR" y no hay barra.
- **Explicación "¿Por qué?":** debajo de la recomendación, la app explica el cálculo: probabilidad de ganar con Monte Carlo, reparto justo, *pot odds* y outs. Añade también una tabla con la **probabilidad de terminar con cada jugada al river** (pareja, trío, escalera, color, full…), con `poker.prob_jugadas`. En el flop y el turn es exacta, porque se recorren todas las cartas que pueden salir (1081 y 46 combinaciones). En el preflop se estima con 2000 repartos. Esta tabla es la probabilidad de *tener* esa jugada, no la de ganar con ella.
- **Legible en cualquier móvil:** en las pruebas, con el móvil en modo oscuro las letras de la explicación casi no se veían, porque salían en un color claro sobre las tarjetas blancas. Ahora la app fuerza el tema claro, usa texto oscuro de alto contraste y pone la explicación en un recuadro propio.
- **Voz:** la app lee la jugada en voz alta ("Sumas 14 contra un 5. Plántate.") con la síntesis de voz del **navegador**: no se envía nada a servicios externos y funciona sin internet. Se puede desactivar.
- **Instalable en el móvil (PWA):** se añade a la pantalla de inicio con el icono de All-In Vision y se abre a pantalla completa. Es una arquitectura cliente-servidor: el móvil hace la foto y el portátil ejecuta YOLO y la lógica. Si no hay wifi común, el portátil se conecta a la zona wifi del móvil.
- **Cámara en la demo:** la opción principal es la **webcam del Pixel por USB** (modo cámara web de Android), que no depende de la red. El plan B es el móvil por wifi con https.
- **Imagen de marca y sin internet:** colores de All-In Vision, logo y Montserrat servida por la propia app (licencia OFL).
- **Seguridad:** por defecto solo se abre en el propio equipo (`127.0.0.1`). Para usarla desde el móvil se publica en la red local a propósito (`APP_HOST=0.0.0.0`) solo durante la demo; fotos limitadas a 10 MB y rivales acotados a 1-5. Revisado con un análisis de seguridad sin hallazgos graves.

### 8.6 Pruebas
92 pruebas unitarias y de integración: categorías de póker, as bajo, desempates, probabilidades conocidas, probabilidad de cada jugada (suma 1 y casos exactos), regla R5, tablas de blackjack, riesgo de pasarse, Hi-Lo, reglas R1-R4, votación, el recorrido completo con detecciones simuladas, el marcador, la app con un modelo simulado, la medida del caso de uso la resolución del blackjack (S17, natural, manos separadas y dobladas) y la preparación de las fotos de la mejora 2 (que nunca entren s01-s04).

## 9. Demo
Dos vídeos grabados con el Pixel y procesados con `predecir.py --guardar` (modelo de la mejora 5, votación 3 de 5, marcador inferior). Los procesados están en `reports/demo/` (no van a git por tamaño).

- **Acierto** ([youtube.com/shorts/EI-VAAr92N4](https://youtube.com/shorts/EI-VAAr92N4), 41 s): mano de póker puesta carta a carta. El modelo lee las 7 cartas (jugador K♣ Q♥; mesa 8♥ A♣ J♦ 5♦ 7♣), sigue flop, turn y river y termina con un 34 % de ganar y la recomendación de pasar. Hay avisos breves mientras se colocan las cartas (K♦ y J♦ en la misma esquina), que la votación y las reglas no dejan pasar como recomendación.
- **Fallo** ([youtube.com/shorts/89AHG1ZHd48](https://youtube.com/shorts/89AHG1ZHd48), 29 s): cartas en abanico, tapándose unas a otras. El modelo ve 3 esquinas de A♦ (una carta enseña como mucho 2) y duda entre 6 y 9. R3 y R4 lo detectan y la app no da una recomendación equivocada: dice "vuelve a enfocar" durante casi todo el vídeo.

**Lección de la grabación:** en la primera toma del acierto la mitad de arriba del encuadre era pared, todas las cartas caían en la mitad de abajo y la app las contaba como del jugador (la separación jugador/mesa es la mitad de la imagen). Se recortó esa franja sin tocar los fotogramas. Es una limitación de uso: la mesa tiene que quedar en la mitad de arriba.

## 10. Riesgo según el RIA
*Detalle: `docs/riesgo_ria.md`.*

**Riesgo mínimo.** No es una práctica prohibida (art. 5), no está en el anexo III (art. 6) y no está en los casos obligatorios de transparencia (art. 50). Hoy queda fuera del RIA como desarrollo sin comercializar (art. 2(8)). Medidas: reglas R1-R4, explicación de cada recomendación, aviso voluntario de IA, sin dinero real, solo mayores de edad y no usar en partidas con dinero (todo ya visible en la app: insignias "+18" y "Sin dinero real" y aviso al pie; falta solo un enlace de ayuda al juego). El riesgo principal es técnico: una carta mal reconocida.

## 11. Limitaciones y trabajo futuro
- **Salto de dominio:** se entrena con cartas sintéticas y se prueba con fotos reales. Siguiente paso: añadir al entrenamiento fotos reales de otras sesiones, sin tocar el test.
- **Solo dos barajas propias:** otra baraja podría fallar.
- **Velocidad en CPU:** exportar a TFLite o CoreML para el móvil.
- **App móvil nativa:** hoy la app web (apartado 8.5) se usa desde el navegador del móvil, pero el modelo corre en el portátil. Trabajo futuro: modelo dentro del móvil (TFLite o CoreML), vídeo continuo con la cámara y corrección por el usuario (aprendizaje activo).
- **RT-DETR** entrenado en GPU, para completar la comparación.
- **Más fotos reales:** la mejora 2 casi dobló el mAP en nuestras fotos con solo 126 fotos nuevas (apartado 6.5). Es la vía con más margen, y la mejora 5 probó una variante barata, multiplicar con variantes las fotos que ya tenemos: mejora poco (0,362 → 0,370, apartado 6.8). Hacen falta fotos nuevas, no copias de las que hay. El test se ejecutó **una sola vez**, con el modelo elegido en validación: 51 % de fotos correctas (apartado 7).
- **Aumentos geométricos:** los giros y la perspectiva empeoraron el modelo (mejora 4, apartado 6.6) porque agrandan las cajas. Habría que corregir las cajas tras girar, o girar solo las fotos antes de etiquetarlas.
- **Abstenciones altas (48 % con la mejora 5; 65 % con la mejora 3):** vienen de cajas contradictorias del modelo. Emparejar las esquinas de una carta (R5) necesitaría el contorno de la carta para ser fiable; un modelo de segmentación o de detección de la carta entera lo permitiría.


---

## Anexo: correspondencia con la rúbrica

Las filas y casillas son las de la rúbrica oficial (5 filas × 4 casillas de 0,5 puntos).

| Fila | Casilla | Evidencia | Dónde |
|---|---|---|---|
| Hello World | Se puede ejecutar | Notebook ejecutado | `notebooks/01_hello_world.ipynb` |
| | Entrega imágenes y datos de detección | Imágenes con cajas, CSV y JSON | `reports/hello_world/` · apartado 2 |
| | Compara dos umbrales | 0,25 frente a 0,50 | apartado 2 |
| | Explica un fallo real | Reina de picas como *book* | apartado 2 |
| Recogida y etiquetado | Documenta procedencia y recogida | Dataset público y fotos propias por sesión | `docs/ficha_dataset.md` (4.1) · apartados 5.1 y 5.2 |
| | Define clases y muestra etiquetas revisadas | 52 clases, reglas de etiquetado, un ejemplo por clase y revisión sin cajas fuera de rango | ficha 4.3, 4.5 y revisión del dataset público |
| | Incluye casos difíciles o negativos | 6/9 girados, solapes y luces distintas; negativo del Hello World y su limitación | ficha 4.5 y 4.8 |
| | Justifica las particiones y evita fugas | Sesiones enteras: s04 validación, s01-s03 test, s05-s10 entrenamiento (con prueba) | apartado 5.3 · ficha 4.7 |
| Pruebas y análisis | Define una medida de éxito | ≥ 80 % de fotos totalmente correctas y ≥ 3 FPS, fijados antes de entrenar | `docs/definiciones.md` · apartado 3 |
| | Compara referencia y mejora en validación | Baseline frente a mejoras 1-5, más los experimentos descartados; runs en MLflow | apartados 6.1-6.8 · `reports/entrenamiento/mlflow_runs.csv` |
| | Muestra el resultado en prueba reservada | Test una sola vez: precisión, recall, mAP y caso de uso en 84 fotos | apartado 7 · `models/03_test_final.ipynb` |
| | Explica un error y su consecuencia | Error silencioso 3♣ → 5♣ (recomendación equivocada) y caso R1 10♣/9♣ (abstención) | apartado 7 · `reports/test/` |
| Demo y stack tecnológico | Ejecuta el flujo en la demo | App web y `predecir.py` sobre vídeo; vídeos de acierto y fallo | apartados 8.5 y 9 · `src/app.py` |
| | La salida sirve para una acción | Subir, igualar, pasar o retirarse en póker; pedir, plantarse, doblar o separar en blackjack | apartados 8.2 y 8.3 |
| | Justifica las herramientas elegidas | YOLO frente a DETR medido; Docker, Roboflow, Colab, MLflow y Gradio | apartado 4 · `docs/comparacion_yolo_detr.md` · `README.md` |
| | Verifica una decisión técnica con una prueba | Reglas R1-R4 medidas con el caso de uso; FPS por formato (ONNX/OpenVINO); curva de umbrales | apartados 6.3, 6.4 y 8.4 |
| Presentación y defensa | Explica el problema y la decisión que apoya | Resultado primero: vídeo de la mesa y jugada recomendada | apartado 1 · diapositiva 2 |
| | Muestra resultados comprensibles | Cifras grandes del test y error ilustrado (3♣ leído como 5♣) | apartado 7 · diapositivas 13-14 |
| | Expone una limitación concreta | Qué hace y qué no; salto de dominio, abstenciones y mesa en la mitad de arriba | apartados 9 y 11 · diapositivas 12 y 14 |
| | Ambas personas intervienen y justifican una decisión | Reparto por diapositivas y preguntas | `docs/defensa.md` |

**Otros entregables:** repositorio reproducible (`README.md`, `Dockerfile`, `configs/data.yaml`, ejemplo de entrada y salida), riesgo RIA (`docs/riesgo_ria.md` · apartado 10) y presentación (`presentacion/all-in-vision_canva.pdf`, 17 diapositivas hechas en Canva con el guion del profesor: caso de uso, dataset, riesgos, flujo, alcance, demo y reflexión).
