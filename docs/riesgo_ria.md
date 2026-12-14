# Análisis de riesgo según el RIA: All-In Vision

Revisado el 2026-12-12 por Julen y Dani. Norma de referencia: **Reglamento (UE) 2024/1689 de Inteligencia Artificial (RIA)**, con las modificaciones del **Reglamento (UE) 2026/1744** (*Digital Omnibus* sobre IA), en vigor desde el 27 de julio de 2026.

> Esto es un análisis académico, no asesoramiento jurídico. Las citas del RIA están tomadas de la versión consolidada de [artificialintelligenceact.eu](https://artificialintelligenceact.eu/) y no se han cotejado con el Diario Oficial.

## 1. Qué es el sistema

| | |
|---|---|
| **Qué hace** | Detecta con YOLO las cartas de una baraja francesa en el vídeo de la cámara del móvil y, con una lógica aparte sin IA, recomienda una jugada: en póker, la probabilidad de ganar y si conviene apostar, igualar o retirarse; en blackjack, la estrategia básica y la cuenta Hi-Lo. |
| **Para qué** | Es una herramienta de **aprendizaje** (entender probabilidades y estrategia básica) y de **accesibilidad** (leer en voz alta las cartas a personas con baja visión). |
| **Qué no hace** | No identifica personas, no usa datos biométricos, no reconoce emociones, no genera imágenes, audio ni texto sintético, no mueve dinero y no se conecta a casas de apuestas. |
| **Quién lo hace** | Un proyecto de clase, sin comercializar. |
| **Datos que trata** | Fotogramas de la mesa (cartas). En el vídeo pueden aparecer manos y, si se enfoca mal, otras personas. |

## 2. Clasificación por niveles de riesgo

El RIA ordena los sistemas en cuatro niveles. Los repasamos de más grave a menos grave.

### 2.1 Prácticas prohibidas (art. 5): **no aplica**, con dos vigilancias

Ninguna práctica del art. 5 describe lo que hace la app. Hay dos apartados que conviene vigilar, porque la app da recomendaciones sobre juegos de azar:

- **Art. 5(1)(a), técnicas manipuladoras:** está prohibido usar técnicas *"purposefully manipulative or deceptive"* que alteren de forma sustancial (*"materially distorting"*) el comportamiento de una persona y le causen o puedan causar *"significant harm"*. La app no está diseñada para que el usuario apueste más: muestra la probabilidad y el motivo, y puede recomendar retirarse.
- **Art. 5(1)(b), explotar vulnerabilidades:** está prohibido aprovechar las vulnerabilidades de una persona *"due to their age, disability"* o por su situación social o económica, alterando su comportamiento con daño significativo. Nuestro público incluye personas con discapacidad visual, y en el juego hay personas vulnerables (menores, personas con ludopatía). Por eso se aplican las medidas del apartado 4 (sin dinero real, solo mayores de edad, sin incentivos a jugar más).

Las prohibiciones del art. 5 se aplican desde el **2 de febrero de 2025**. Las nuevas que añadió el Omnibus (contenido íntimo no consentido y abuso sexual infantil) no tienen relación con este sistema.

### 2.2 Alto riesgo (art. 6 y anexo III): **no aplica**

- **Art. 6(1), anexo I:** la app no es un componente de seguridad de un producto regulado (máquinas, juguetes, productos sanitarios...).
- **Art. 6(2), anexo III:** sus ocho áreas son biometría, infraestructuras críticas, educación y formación profesional, empleo, acceso a servicios esenciales públicos y privados, garantía del cumplimiento del Derecho, migración y fronteras, y justicia y procesos democráticos. **Ninguna habla de juegos de azar, apuestas ni accesibilidad.**
  - *Educación (punto 3):* aunque la presentemos como herramienta de aprendizaje, el anexo III se refiere a sistemas que deciden el acceso, la admisión o la evaluación en centros educativos. La app no evalúa a nadie ni decide nada sobre su formación.
  - *Servicios esenciales (punto 5):* se refiere a prestaciones públicas, solvencia, seguros de vida y salud y emergencias, no a juegos.

Aunque lo fuera, las obligaciones de alto riesgo del anexo III no se aplican hasta el **2 de diciembre de 2027** (antes del Omnibus era el 2 de agosto de 2026).

### 2.3 Riesgo limitado, transparencia (art. 50): **aplica solo en parte y de forma voluntaria**

El art. 50 se aplica desde el **2 de agosto de 2026** e impone deberes de transparencia en cuatro casos:

| Caso del art. 50 | ¿Aplica? |
|---|---|
| 50(1) Sistemas que **interactúan directamente** con personas (por ejemplo, chatbots): hay que avisar de que es una IA, salvo que sea obvio | Dudoso: la app no conversa, pero sí da indicaciones a la persona. **Lo aplicamos igualmente**: la pantalla indica que las cartas las detecta un modelo de IA que puede equivocarse. |
| 50(2) Contenido **sintético** (audio, imagen, vídeo, texto generados) | No: la app no genera contenido. La voz que lee las cartas sería síntesis de voz, pero solo lee datos y no se hace pasar por una persona. |
| 50(3) Reconocimiento de **emociones** o categorización **biométrica** | No. |
| 50(4) **Ultrasuplantaciones** (*deep fakes*) o textos de interés público | No. |

### 2.4 Riesgo mínimo: **esta es la clasificación**

**All-In Vision es un sistema de riesgo mínimo.** No tiene obligaciones específicas en el RIA, más allá de dos cosas:

- **Alfabetización en IA (art. 4, desde el 2 de febrero de 2025):** quien hace o despliega la IA debe procurar que quienes la usan tengan *"a sufficient level of AI literacy"*. Lo cubrimos con la pantalla de ayuda y con la documentación (qué hace el modelo, cuánto acierta y cuándo falla).
- **Códigos de conducta voluntarios (art. 95):** el RIA anima a aplicar de forma voluntaria requisitos de alto riesgo y a evaluar el impacto *"on vulnerable persons"*, también *"as regards accessibility for persons with a disability"*. Las medidas del apartado 4 van en esa línea.

### 2.5 Además: hoy el proyecto queda fuera del RIA

- **Art. 2(8):** el RIA *"does not apply to any research, testing or development activity"* anterior a la comercialización o puesta en servicio. Es nuestro caso mientras sea un proyecto de clase. Esto no cubre las pruebas en condiciones reales con usuarios.
- **Art. 2(10):** tampoco se aplica a las obligaciones de quien despliega la IA cuando es una persona física que la usa *"in the course of a purely personal non-professional activity"*. Es lo que haría un jugador con su móvil.

Si la app se publicara en una tienda de aplicaciones, pasaría a estar dentro del RIA como sistema de riesgo mínimo (apartado 2.4).

## 3. Riesgos concretos y su gravedad

Aunque el RIA no lo exija para el riesgo mínimo, analizamos los riesgos reales del sistema:

| # | Riesgo | Por qué puede pasar | Gravedad | Medida (apartado 4) |
|---|---|---|---|---|
| R-1 | **Carta mal reconocida → recomendación equivocada con total seguridad** (el error de mayor impacto de `docs/definiciones.md`, sobre todo 6↔9) | El modelo confunde cartas parecidas. En val_propia el baseline confunde AH→AD, 3D→2D y, en vídeo, 3♦→2♦ | Alta | M1, M2, M3 |
| R-2 | **Exceso de confianza** del usuario en la recomendación | La app muestra un número (por ejemplo "53 %") que parece exacto | Media | M2, M4 |
| R-3 | **Fomentar el juego problemático** o el juego de menores | Es una app de póker y blackjack | Alta | M5, M6 |
| R-4 | **Uso para hacer trampas** en casinos o partidas con dinero (contar cartas, consultar el móvil en la mesa) | La cuenta Hi-Lo y la probabilidad de ganar dan ventaja | Media | M6, M7 |
| R-5 | **Privacidad**: el vídeo puede captar la cara o las cartas de otras personas | La cámara graba la mesa entera | Media | M8 |
| R-6 | **Sesgo de datos**: funciona peor con barajas, luces o fondos distintos de los del entrenamiento | Se entrena con un dataset sintético de 720×720 y se valida con dos barajas nuestras (Fournier de Julen y la de Dani) | Media | M1, M9 |
| R-7 | **Personas con baja visión**, que no pueden comprobar ellas mismas si la carta detectada es correcta | Es el público de la idea de accesibilidad | Alta | M1, M3, M10 |

## 4. Medidas

| Medida | Qué hace | Estado |
|---|---|---|
| **M1** Reglas de la baraja R1-R4 | Si dos clases compiten por la misma esquina, si salen más esquinas de las posibles, si una carta se repite o si un 6/9 sale con poca confianza, la app **no recomienda nada** y dice "vuelve a enfocar" (`src/cartas.py`, `docs/logica_juego.md`) | ✅ Hecho |
| **M2** Mostrar el motivo | Cada recomendación va con su porqué (probabilidad, reparto justo, pot odds) | ✅ Hecho |
| **M3** Mostrar qué cartas ha visto | La pantalla siempre muestra las cartas detectadas, para que el usuario pueda detectar un error | ✅ Hecho (`predecir.py`) |
| **M4** Aviso de IA (art. 50(1), voluntario) | "Las cartas las detecta una IA que puede equivocarse: la recomendación es orientativa." | ✅ En la app (aviso al pie, `src/app.py`) |
| **M5** Sin dinero real | La app no admite apuestas ni pagos, ni enlaza a casas de apuestas | ✅ Por diseño |
| **M6** Solo mayores de edad y uso formativo | Aviso de edad y de uso formativo: insignias "+18" y "Sin dinero real" y el aviso "Solo mayores de 18 · sin dinero real" (`src/app.py`). El enlace a ayuda (por ejemplo, [jugarbien.es](https://www.jugarbien.es/)) **no está** en la app | ✅ En la app (sin enlace de ayuda) |
| **M7** No usar en partidas reales con dinero | Las normas de los casinos y la regulación del juego quedan fuera del RIA y **no las hemos analizado**. Lo indicamos como condición de uso | ✅ En la app ("Sin dinero real") y en el README |
| **M8** Procesar en el momento, sin guardar | El vídeo se analiza fotograma a fotograma. `--guardar` solo existe para hacer la demo, y no se graban caras | ✅ Por diseño |
| **M9** Medir con fotos reales nuestras | Validación y test con nuestras fotos (sesiones separadas) y con variantes de luz y ángulo; se informa del resultado, aunque sea malo | ✅ Hecho / test al final |
| **M10** Accesibilidad con doble confirmación | Leer en voz alta también la confianza, y no leer ninguna recomendación si hay avisos | 💡 Trabajo futuro |

## 5. Conclusión

- **Clasificación: riesgo mínimo.** No es una práctica prohibida, no está en el anexo I ni en el anexo III, y no está en los casos obligatorios del art. 50.
- **Hoy, fuera del RIA** como proyecto de desarrollo sin comercializar (art. 2(8)).
- Si se publicara: **alfabetización en IA** (art. 4) y, de forma voluntaria, **transparencia** (art. 50(1)) y un código de conducta (art. 95).
- El riesgo principal no es legal sino **técnico**: una carta mal reconocida da una recomendación equivocada con total seguridad. Por eso la app prefiere **no decir nada** antes que decir algo mal (M1).

## Fuentes

- RIA (versión consolidada): [art. 2](https://artificialintelligenceact.eu/article/2/), [art. 4](https://artificialintelligenceact.eu/article/4/), [art. 5](https://artificialintelligenceact.eu/article/5/), [art. 6](https://artificialintelligenceact.eu/article/6/), [anexo III](https://artificialintelligenceact.eu/annex/3/), [art. 50](https://artificialintelligenceact.eu/article/50/), [art. 95](https://artificialintelligenceact.eu/article/95/), [art. 113](https://artificialintelligenceact.eu/article/113/) (fechas de aplicación).
- Digital Omnibus, Reglamento (UE) 2026/1744: [resumen en artificialintelligenceact.eu](https://artificialintelligenceact.eu/ai-act-explorer/digital-omnibus/), [aiactguide.net](https://aiactguide.net/digital-omnibus/), [Cooley](https://cdp.cooley.com/digital-ai-omnibus-delays-key-deadlines-introduces-new-rules/).
