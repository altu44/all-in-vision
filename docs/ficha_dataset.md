# Ficha del dataset: All-In Vision

Detección de las 52 cartas de la baraja francesa con YOLO. Proyecto de Julen Altuna y Daniel (SAA, Unidad 5, CEBANC).

Última actualización: 2026-12-10.

## 1. Resumen

| Conjunto | Uso | Imágenes | Cajas | Origen |
|---|---|---|---|---|
| **Playing Cards v3** (público) | Entrenamiento y validación | 10.100 | 40.400 | Roboflow Universe, sintético |
| **Fotos propias** | Test reservado (métrica principal) | 107 | 742 | Hechas por el equipo con el móvil |
| **Fotos propias aumentadas** | Test de robustez | 1.414 (107 originales + 1.307 variantes) | 9.797 | Generadas con `src/aumentar_test.py` |

La idea es entrenar solo con el dataset público y medir con fotos nuestras, que el modelo no ha visto nunca. Así sabemos si funciona fuera del dataset con el que aprendió: con nuestras barajas, nuestra luz y nuestro móvil.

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
| `s02_julen_dificil` | Baraja de Julen (Fournier) | Difícil **[completar: qué la hace difícil]** | 17 | 81 |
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

- **Herramienta:** Roboflow Annotate (proyecto privado `all-in-vision-propia`, versión 1, exportado en formato YOLO).
- **Quién:** Julen y Dani. **[Completar: qué sesiones etiquetó cada uno.]**
- **Fechas:** 2026-12-09 y 2026-12-10.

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

### 4.6 Problema pendiente

Roboflow exportó las fotos **redimensionadas a 512 × 512 estirándolas** (opción *Resize* activada por defecto). Como las fotos del móvil no son cuadradas, las cartas salen algo deformadas. **Pendiente:** crear una versión nueva sin *Resize*, exportar otra vez y regenerar el test de robustez.

## 5. Test de robustez (fotos aumentadas)

Generado con `src/aumentar_test.py` (semilla 42, reproducible):

- De cada una de las 107 fotos salen **entre 10 y 15 variantes**, más la original. Total: 1.414 imágenes y 9.797 cajas.
- Cada variante combina al azar 2-4 transformaciones:
  - **geométricas:** giro de hasta ±15°, escala 0,85-1,15, perspectiva leve, desplazamiento;
  - **de luz y color:** brillo y contraste, gamma 0,6-1,6, tono y saturación;
  - **de calidad:** desenfoque, ruido, compresión JPEG de calidad 40-70, sombra o viñeteado.
- Las cajas se transforman junto con la imagen. Si una carta queda casi fuera de la imagen (menos del 40 % visible), su caja se descarta.
- **Sin volteos en espejo**, por la misma razón que en el apartado 3.
- `data/propias/test_aumentado/procedencia.csv` indica de qué foto sale cada variante y qué transformaciones lleva.

**Cómo se usa:** las variantes **no cuentan como fotos nuevas**. Son la misma escena con otro aspecto. Por eso:
- la **métrica principal** se calcula solo con las 107 originales;
- las variantes sirven para medir **cuánto empeora** el modelo con giros, poca luz o desenfoque.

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
- **Imágenes estiradas** a 512 × 512 (apartado 4.6), pendiente de corregir.
