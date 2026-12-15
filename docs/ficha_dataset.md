# Ficha del dataset: All-In Vision

Detección de las 52 cartas de la baraja francesa con YOLO. Proyecto de Julen Altuna y Daniel (SAA, Unidad 5, CEBANC).

Última actualización: 2026-12-14.

## 1. Resumen

| Conjunto | Uso | Imágenes | Cajas | Origen |
|---|---|---|---|---|
| **Playing Cards v3** (público) | Entrenamiento y validación | 10.100 | 40.400 | Roboflow Universe, sintético |
| **Fotos propias s01-s03** | Test reservado (métrica principal) | 84 | 595 | Hechas por el equipo con el móvil |
| **Fotos propias s01-s03 aumentadas** | Test de robustez | 1.468 (84 originales + 1.384 variantes) | 10.378 | Generadas con `src/aumentar_test.py` |
| **Fotos propias s04 + variantes** | Validación propia (elegir el mejor modelo) | 293 (23 originales + 270 variantes) | 1.874 | Ídem |
| **Fotos propias s05-s10** (Roboflow v4) | **Solo entrenamiento**, desde la mejora 2 | 126 | sin contar | Hechas por el equipo con el móvil (otros fondos y luces) |
| **Validación pública aumentada** | Validación (confirmar la elección) | 2.020 variantes | 8.071 | Ídem, sobre la validación pública |

La idea de partida era entrenar solo con el dataset público y medir con fotos nuestras. Eso se cumple en el baseline y la mejora 1. Desde la mejora 2 se añaden al entrenamiento las sesiones nuevas s05-s10 (apartado 4.7), pero **s01-s04 (test y validación propia) nunca se entrenan**. Así sabemos si funciona fuera del dataset con el que aprendió: con nuestras barajas, nuestra luz y nuestro móvil.

## 2. Clases

52 clases, una por carta. El nombre es el **valor** seguido del **palo**, en mayúsculas y sin espacios.

- Valores: `A 2 3 4 5 6 7 8 9 10 J Q K`
- Palos (inicial en inglés): `S` picas (*Spades*), `H` corazones (*Hearts*), `D` diamantes (*Diamonds*), `C` tréboles (*Clubs*).
- Ejemplos: `AS` = as de picas, `10H` = diez de corazones, `QD` = reina de diamantes.

El orden de los identificadores (0-51) es el de `data/cartas/data.yaml` y es el mismo en todos los conjuntos. El script de aumento reasigna los identificadores **por nombre**, así que aunque Roboflow exportara las clases en otro orden seguirían cuadrando.

## 3. Dataset público: Playing Cards v3

| Campo | Valor |
|---|---|
| Autor | Augmented Startups |
| URL | https://universe.roboflow.com/augmented-startups/playing-cards-ow27d/dataset/3 |
| Versión | v3 `original_raw-images` |
| Licencia | Dominio público (*Public Domain*) |
| Tipo | Sintético: cartas recortadas y pegadas sobre fondos variados |
| Tamaño de imagen | 720 × 720 |
| Particiones | train 7.070 · valid 2.020 · test 1.010 |
| Cajas | 4 por imagen (siempre 3 cartas en abanico) |
| Cajas por clase (train) | entre 494 y 590, bastante equilibrado |

**Por qué este y no otro:**
- Tiene las 52 clases y una licencia que permite usarlo sin restricciones.
- Elegimos la **v3** y no la v4 porque la v4 incluye aumentos con **volteos en espejo**. Una carta reflejada no existe en la realidad y confundiría al modelo.
- Plan B, si falla con fotos reales: *card-deck-52-extended* (1.390 fotos reales, CC BY 4.0). No se puede mezclar con este porque etiqueta la carta entera en vez de la esquina.

**Revisión que hicimos:** ninguna imagen sin etiquetas, ninguna caja fuera de rango y ninguna imagen repetida entre particiones (sin fugas).

## 4. Fotos propias

### 4.1 Recogida

Las fotos se hicieron el 2026-12-09 en clase, con el móvil, en 4 sesiones. **Cada sesión es un grupo cerrado**: todas sus fotos van al mismo conjunto. Eso evita que fotos casi iguales acaben repartidas entre entrenamiento y test (fuga de datos).

| Sesión | Baraja | Condiciones | Fotos | Cajas |
|---|---|---|---|---|
| `s01_julen_luz_buena` | Baraja de Julen (Fournier) | Buena luz | 37 | 264 |
| `s02_julen_dificil` | Baraja de Julen (Fournier) | Difícil: cartas en la mano con los dedos tapando esquinas, manos moviéndose delante (desenfoque), fondo cargado (teclado, cables, pantalla), cartas muy solapadas, giradas en todos los ángulos y alguna cortada por el borde. La luz es normal | 17 | 81 |
| `s03_dani_luz_buena` | Baraja de Dani | Buena luz | 30 | 250 |
| `s04_dani_fondo_silla` | Baraja de Dani | Fondo de tela de silla; incluye 19 fotogramas de vídeo | 23 | 147 |
| **Total** | | | **107** | **742** |

Móvil de Julen: Google Pixel 11 Pro.

### 4.2 Preparación

Todo se hizo antes de subir las fotos a Roboflow:

1. **Renombrado** a `sXX_NNN.jpg`. La tabla `data/propias/raw/renombrado.csv` guarda el nombre original de cada foto.
2. **Ubicación GPS borrada** de los metadatos EXIF en las 34 fotos que la tenían. Se hizo sin recomprimir la imagen y comprobamos píxel a píxel que no cambiaba.
3. **Fotogramas de vídeo** (sesión s04): 19 fotogramas, uno cada ~2,75 s. De cada momento se cogió el más nítido de ±0,5 s, medido con la varianza del Laplaciano (una medida de nitidez).
4. **Descartados:** 3 vídeos duplicados y 2 PDF escaneados (en `data/propias/descartados/`).
5. **Foto excluida:** `s01_001.jpg` sale con dos compañeros (Igor y Maitane). **No se usa en el proyecto** (decisión del 2026-12-10): no se subió a Roboflow ni forma parte de ningún conjunto. Ver el apartado 6.

De 108 fotos quedan **107 etiquetadas**.

### 4.3 Etiquetado

- **Herramienta:** Roboflow Annotate (proyecto privado `all-in-vision-propia`, exportado en formato YOLO: v1 con las sesiones s01-s04, v3 sin *Resize* y v4 con las sesiones nuevas s05-s10 añadidas).
- **Quién:** Julen y Dani, la mitad de las fotos cada uno.
- **Fechas:** 2026-12-09 y 2026-12-10 (s01-s04); sesiones s05-s10 después, para la mejora 2.

**Reglas de etiquetado** (las mismas que el dataset público, para que las cajas signifiquen lo mismo):

1. **Una caja por cada esquina visible** de la carta, ajustada al índice (número y palo pequeño). No se etiqueta la carta entera.
2. Si una carta muestra dos esquinas, lleva dos cajas con la misma clase.
3. Si una esquina está tapada o cortada y **no se puede leer**, no se etiqueta.
4. Las clases se **eligen de la lista** de 52, no se escriben a mano.

**Control de calidad:**
- Durante el etiquetado aparecieron por error las clases `0` y `Q D`. Se corrigieron en Roboflow antes de exportar: la exportación final tiene exactamente las 52 clases correctas.
- Las 107 fotos tienen etiquetas y ninguna está vacía.
- Hay 1 etiqueta en forma de polígono en lugar de caja (`s03_001`). Los scripts la convierten en su caja envolvente.

### 4.4 Cajas por clase

Aparecen las 52 clases. El mínimo es 6 cajas (`6D`, `6S`, `7S`) y el máximo 34 (`3D`).

| | A | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | J | Q | K |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **S** ♠ | 21 | 17 | 9 | 16 | 11 | 6 | 6 | 14 | 21 | 11 | 16 | 10 | 9 |
| **H** ♥ | 30 | 16 | 14 | 14 | 15 | 10 | 13 | 12 | 8 | 15 | 16 | 20 | 14 |
| **D** ♦ | 16 | 14 | 34 | 20 | 16 | 6 | 18 | 14 | 8 | 16 | 10 | 8 | 8 |
| **C** ♣ | 11 | 10 | 11 | 20 | 14 | 19 | 19 | 9 | 13 | 12 | 21 | 7 | 24 |

Con tan pocas cajas en algunas clases, la métrica de esas cartas será poco fiable (una sola caja fallada cambia mucho el porcentaje). Por eso el resultado principal se da sobre el total y no carta por carta.

### 4.5 Ejemplos por clase

Un recorte real de cada clase, sacado de nuestras fotos:

![Un ejemplo por clase](../reports/figures/ejemplos_por_clase.png)

**Dificultad que se ve en los ejemplos:** el 6 y el 9 girados 180° se parecen mucho (comparar `6S` con `9S`). El modelo tiene que fijarse en la posición del índice dentro de la carta.

### 4.6 Problema resuelto: fotos estiradas al exportar

Roboflow exportó las fotos **redimensionadas a 512 × 512 estirándolas** (opción *Resize* activada por defecto). Como las fotos del móvil no son cuadradas, las cartas salían algo deformadas. **Resuelto:** se creó la versión 3 sin *Resize*, se exportó otra vez y se regeneraron los conjuntos aumentados (las imágenes se reducen a 1280 px de lado mayor sin deformarlas).

### 4.7 Sesiones nuevas s05-s10 (solo entrenamiento)

- **Qué son:** 126 fotos nuevas en 6 sesiones (s05-s10), con otros fondos y luces, etiquetadas con las mismas reglas del apartado 4.3 y exportadas en la **versión 4** del proyecto de Roboflow (`all-in-vision-propia`).
- **Uso:** **solo entrenamiento**, desde la mejora 2 (`notebooks/03_mejora2_colab.ipynb`). `src/preparar_mejora2.py` descarta las sesiones s01-s04 (test y validación propia) y tiene una prueba que lo comprueba. Cada foto se repite 5 veces en la mejora 2 y 3.
- **Reparto final:** s01-s03 = test, s04 = validación propia, s05-s10 = entrenamiento. Ninguna sesión está en dos conjuntos.
- **Mejora 5:** las fotos de entrenamiento se amplían con 20 variantes offline por foto, **sin giros ni perspectiva** (`src/aumentar_test.py --sin-giros`), en lugar de repetirlas 5 veces idénticas (informe, apartado 6.8).
- *Nota:* los recuentos por sesión y las cajas por clase de s05-s10 no se han tabulado aquí (los datos propios no están en el repositorio). El apartado 4.4 cuenta solo s01-s04.

### 4.8 Casos negativos (fotos sin cartas)

El dataset propio **no tiene fotos sin cartas**: las 107 fotos de s01-s04 y las 126 de s05-s10 llevan cartas etiquetadas. El único caso negativo del proyecto es `03_sin_objetos.jpg` del Hello World (sin cartas ni objetos de las clases evaluadas). Es una limitación: no medimos los falsos positivos en escenas vacías. El sistema se apoya en la **abstención** y en las **reglas de la baraja** (R1-R4): si el modelo inventa una carta duplicada, solapada o dudosa, la app dice "vuelve a enfocar" en lugar de recomendar.

### 4.9 Muestra de datos que se entrega

Las fotos propias **no se publican** (salen personas y habitaciones; `data/` está en `.gitignore`). Lo que sí va en el repositorio es `examples/`: una foto del dataset público (`examples/entrada/carta_publica.jpg`) con su resultado (`examples/salida/`), más las cifras de `reports/` y los recortes de `reports/figures/ejemplos_por_clase.png`. Las instrucciones para descargar el dataset público y rehacer los conjuntos propios están en el README.

## 5. Test de robustez (fotos aumentadas)

Generado con `src/aumentar_test.py` (semilla 42, reproducible):

- De cada una de las 84 fotos del test (sesiones s01, s02 y s03) salen **entre 14 y 19 variantes**, más la original. Total: 1.468 imágenes y 10.378 cajas.
- Cada variante combina al azar 2-4 transformaciones:
  - **geométricas:** giro de hasta ±15°, escala 0,85-1,15, perspectiva leve, desplazamiento;
  - **de luz y color:** brillo y contraste, gamma 0,6-1,6, tono y saturación;
  - **de calidad:** desenfoque, ruido, compresión JPEG de calidad 40-70, sombra o viñeteado.
- Las cajas se transforman junto con la imagen. Si una carta queda casi fuera de la imagen (menos del 40 % visible), su caja se descarta.
- **Sin volteos en espejo**, por la misma razón que en el apartado 3.
- `data/propias/test_aumentado/procedencia.csv` indica de qué foto sale cada variante y qué transformaciones lleva.

**Cómo se usa:** las variantes **no cuentan como fotos nuevas**. Son la misma escena con otro aspecto. Por eso:
- la **métrica principal** se calcula solo con las 84 originales;
- las variantes sirven para medir **cuánto empeora** el modelo con giros, poca luz o desenfoque.

### 5.1 Validación para elegir el modelo

Problema: la validación pública se parece demasiado al entrenamiento (siempre 3 cartas en abanico, 720 × 720). El baseline ya pasa de **0,99 de mAP50 en la época 6**, así que no sirve para decidir qué modelo es mejor. Y el test no se puede usar para elegir, porque entonces dejaría de ser un examen honesto.

Solución (decidida el 2026-12-10):
- **Validación propia: la sesión s04 entera** (baraja de Dani, fondo de silla). Se elige s04 porque así el test conserva las dos barajas y la sesión difícil (s02), y porque 19 de sus 23 fotos son fotogramas de vídeo muy parecidos entre sí, que en el test casi contarían como una sola foto. Coste: el test pasa de 107 a 84 fotos y ya no mide el fondo de silla. Se genera con `--sesiones s04` y 10-15 variantes por foto, en `data/propias/val_propia/`.
- **Validación pública aumentada:** una variante transformada por cada imagen de la validación pública (2.020), en `data/cartas/valid_aumentado/`. Mismas transformaciones que el test.
- **Cómo se elige el mejor modelo:** 1) mAP50-95 en la validación propia; 2) mAP50-95 en la validación pública aumentada, para confirmar; 3) FPS para desempatar. El test se ejecuta una sola vez, con el modelo ya elegido.

Ninguna sesión está en dos conjuntos a la vez (comprobado por nombre de archivo).

## 6. Permisos y privacidad

- **Dataset público:** dominio público, sin restricciones de uso.
- **Fotos propias:** hechas por el equipo, solo para uso académico. Las fotos no se suben a GitHub (`data/` está en `.gitignore`).
- **Personas:** la única foto con personas identificables (`s01_001.jpg`) queda fuera de Roboflow y del repositorio. Como no se usa, no se ha pedido la firma de la autorización de imagen; la plantilla queda en `docs/permisos/autorizacion_imagen_plantilla.pdf` por si se necesitara en el futuro.
- **Metadatos:** se borró la ubicación GPS de todas las fotos.

## 7. Limitaciones conocidas

- **Cambio de dominio:** se entrena con cartas sintéticas y se prueba con fotos reales. Es justo lo que queremos medir, pero el resultado puede ser bajo.
- **Diseño de las cartas:** solo hay dos barajas propias. Una baraja con otro diseño de figuras o índices podría fallar.
- **Composición fija del dataset público:** siempre 3 cartas en abanico. Las fotos con muchas cartas o muy separadas son nuevas para el modelo.
- **Pocas cajas por clase** en el test propio (6-34): las métricas por carta tienen mucha variación.
- **Imágenes estiradas** a 512 × 512 en la primera exportación de Roboflow: ya corregido (apartado 4.6).
