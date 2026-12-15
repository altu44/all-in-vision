# Defensa: guion y preguntas probables

> Material para ensayar, no para entregar.

Presentación: 15-20 min + preguntas, con el guion del profesor. Diapositivas: `presentacion/all-in-vision_canva.pdf` (Canva, 17 diapositivas). Ritmo: ~130 palabras por minuto. Las notas de `presentacion/notas.js` son de la versión anterior (21 diapositivas): sirven como texto de apoyo.

## 1. Guion cronometrado (17 diapositivas)

Hilo: "de un modelo casi perfecto en el laboratorio a uno que funciona en una mesa real".

| # | Diapositiva | Bloque del guion | Habla | Tiempo | Idea clave |
|---|---|---|---|---|---|
| 1 | Portada | Caso de uso (1 min) | Julen | 0:10 | Quiénes somos |
| 2 | Apuntas a la mesa. Te dice qué jugar. | Caso de uso | Julen | 0:50 | Resultado primero: el vídeo lee 7 cartas y recomienda pasar con un 34 %; botón al vídeo en YouTube |
| 3 | Dos fuentes de cartas | Dataset (5 min) | Dani | 1:00 | 10.100 sintéticas (v3, sin espejo) + 233 fotos nuestras con 2 barajas |
| 4 | Etiquetamos esquinas, no cartas | Dataset | Dani | 1:00 | Una caja por esquina visible, 52 clases, mitad de las fotos cada uno |
| 5 | Cada sesión, en un solo conjunto | Dataset | Dani | 0:50 | Público 70/20/10 % (7.070/2.020/1.010); nuestras 233 fotos 54/10/36 % (126 s05-s10 / 23 s04 / 84 s01-s03) por sesión: sin fugas |
| 6 | Aumentar datos: qué sirvió y qué no | Dataset | Julen | 1:10 | Escala (m1) y 20 variantes sin giros (m5, final) sí; giros (m4) y espejo no |
| 7 | 0,18 → 0,37 | Dataset | Julen | 0:40 | El salto lo dieron 126 fotos reales (m2: 0,19 → 0,35) |
| 8 | Riesgo mínimo. Y aun así, con cuidado | Riesgos (2 min) | Dani | 1:00 | RIA: riesgo mínimo; +18, sin dinero real, si duda no recomienda |
| 9 | Nuestras fotos, sin datos de nadie | Riesgos | Dani | 1:00 | RGPD: GPS borrado en 34 fotos, s01_001 excluida, fotos fuera de GitHub |
| 10 | Cómo trabajamos | Flujo | Dani | 1:10 | Roboflow → Colab → MLflow → Docker → Gradio (la app web). Evolución del modelo (mAP50-95 en val propia / fotos bien de 23 / errores silenciosos): baseline 0,179 / 0 / 30,4 %, m1 0,194 / 0 / 39,1 %, m2 0,350 / 2 / 13,0 %, m3 0,362 / 5 / 13,0 %, m4 0,340 descartada, m5 0,370 / 7 / 21,7 % (elegida); test 0,894 mAP50; todo en pareja (Colab: m2-m4 Julen, m5 Dani) |
| 11 | YOLO ve. El código decide. | Flujo | Julen | 0:50 | Cámara → YOLO → reglas → probabilidad → jugada; R1-R4 activas y R5 probada y desactivada; YOLO 71 ms frente a DETR 654 ms |
| 12 | Qué hace y qué no | Alcance (4 min) | Dani | 1:00 | ~16 FPS en CPU; no cuenta fichas, no sirve para cualquier baraja, el móvil es solo la cámara |
| 13 | 1.468 imágenes que nunca había visto | Alcance | Julen | 1:30 | Test una vez con la mejora 5: 84 originales + 1.384 variantes; mAP50 0,894 en las originales (0,839 en las variantes), 51 % de fotos enteras (objetivo 80 %), 11,9 % de errores silenciosos, 0 confusiones 6↔9 |
| 14 | Ve un 3♣. Dice 5♣. | Alcance | Julen | 1:30 | Error silencioso y por qué: salto de dominio y dos barajas; 31 de 41 fallos avisan |
| 15 | Ahora, en directo. | Demo (5 min) | Julen y Dani | 4:00 | Póker con la webcam del Pixel por USB, "¿Por qué?", blackjack; plan B wifi, plan C vídeos |
| 16 | Un acierto y un fallo | Demo | Dani | 1:00 | Los vídeos grabados: el fallo acaba en "vuelve a enfocar" |
| 17 | Mejor callar que mentir. | Reflexión (1 min) | Julen y Dani | 1:00 | Diapositiva de fondo: datos reales, callar antes que mentir, test una sola vez |
| | **Total** | | | **~19:40** | Deja ~0:20 de margen sobre 20 min |

**Reparto:** Julen ~9:40 y Dani ~10:00.
- **Julen:** 1-2 (caso de uso), 6-7 (aumento de datos), 11 (YOLO y reglas), 13-14 (test y errores), el póker de la demo (2:30) y la primera mitad de la reflexión.
- **Dani:** 3-5 (dataset), 8-9 (riesgos), 10 (flujo y evolución del modelo), 12 (alcance), el blackjack de la demo (1:30), la 16 (vídeos) y la segunda mitad de la reflexión.
- En la demo, el que no habla reparte las cartas y mueve la cámara.

**Relevo:** Julen 1-2 → Dani 3-5 → Julen 6-7 → Dani 8-10 → Julen 11 → Dani 12 → Julen 13-14 → Julen (póker) y Dani (blackjack) 15 → Dani 16 → Julen y Dani 17. Cada uno debe poder contar también las diapositivas del otro: el profesor puede preguntar a cualquiera.

**Ensayo:** cronometrar 2 veces entera. Si pasa de 20 min, recortar primero la demo en directo (dejar la 16) y la 10, nunca la 2, la 13 ni la 14.

## 2. Qué decir en cada diapositiva

No hay que aprenderlo de memoria: es para ensayar el hilo y las cifras. Lo que va entre corchetes es una acción, no se dice.

### Julen · 1. Portada (0:10)
"Buenas. Somos Julen y Dani, y os presentamos All-In Vision: un detector de cartas con YOLO que te dice qué jugar al póker y al blackjack."

### Julen · 2. Apuntas a la mesa. Te dice qué jugar. (0:50)
[El vídeo se reproduce solo.]
"Empezamos por el resultado. Esto es la app en directo: apuntamos con el móvil a la mesa y el modelo lee las cartas. En la mano tenemos K de tréboles y Q de corazones, y en la mesa van saliendo flop, turn y river. Con las siete cartas leídas, calcula que tenemos un 34 % de ganar y nos recomienda pasar. Todo eso en tiempo real, en la CPU de un portátil. El vídeo completo está en YouTube, en el botón de abajo. Y ahora os contamos cómo hemos llegado hasta aquí: de un modelo casi perfecto en el laboratorio a uno que funciona en una mesa de verdad. Dani empieza por los datos."

### Dani · 3. Dos fuentes de cartas (1:00)
"Nuestros datos vienen de dos fuentes. La primera es un dataset público de Roboflow con 10.100 imágenes de cartas sintéticas, ya etiquetadas y de dominio público. Elegimos la versión 3 y no la 4 por un motivo muy concreto: la 4 trae cartas en espejo, y una carta reflejada no existe en ninguna baraja, así que el modelo aprendería algo falso.
La segunda fuente son 233 fotos nuestras, hechas con el móvil en 10 sesiones distintas y con dos barajas, la de Julen y la mía. Cambiamos fondos y luces a propósito, porque lo sintético es demasiado limpio. Antes de usarlas borramos el GPS y comprobamos que no salía nadie."

### Dani · 4. Etiquetamos esquinas, no cartas (1:00)
"Una decisión clave fue qué etiquetar. No ponemos una caja a la carta entera, sino una caja en cada esquina visible, ajustada al índice: el número y el palo. Así, aunque una carta esté medio tapada por otra, sigue leyéndose por la esquina que asoma. Son 52 clases, una por carta. Y una regla que nos pusimos: si una esquina no se lee a simple vista, no se etiqueta, porque no queremos enseñar al modelo a adivinar. Etiquetamos en Roboflow, la mitad de las fotos cada uno."

### Dani · 5. Cada sesión, en un solo conjunto (0:50)
"Las particiones. El dataset público viene repartido 70 % entrenamiento, 20 % validación y 10 % test. Nuestras 233 fotos las repartimos por sesión: 126 para entrenar, que es un 54 %; 23 de la sesión 4 para elegir el modelo, un 10 %; y 84 de las sesiones 1 a 3 para el test final, un 36 %. ¿Por qué por sesión? Porque dos fotos de la misma sesión son casi iguales. Si una cae en entrenamiento y otra en test, el modelo aprueba de memoria. Eso es una fuga de datos, y así la evitamos. El test, además, se usa una sola vez. Julen sigue con el aumento de datos."

### Julen · 6. Aumentar datos: qué sirvió y qué no (1:10)
"Para que el modelo aguante luces y fondos distintos, aumentamos los datos. Probamos cuatro cosas. Dos funcionaron: cambiar la escala, para que vea cartas más pequeñas y más grandes, que subió el mAP un poco, 0,015; y generar 20 variantes de cada foto nuestra con cambios de luz, desenfoque, ruido y sombras, pero sin giros. Ese es nuestro modelo final, la mejora 5.
Y dos no funcionaron. Los giros y la perspectiva empeoraron el modelo: al girar la imagen, la caja de la esquina se agranda y el modelo aprende cajas peores. Y el espejo no lo usamos nunca, por lo mismo que antes: una carta reflejada no existe."

### Julen · 7. 0,18 → 0,37 (0:40)
"Pero la lección más importante es esta. Del primer modelo al final, el mAP50-95 en nuestras fotos pasó de 0,18 a 0,37: se duplicó. Y casi todo el salto lo dieron 126 fotos reales, en la mejora 2, que lo subió de 0,19 a 0,35. Ningún truco de aumento de datos se le acercó. Con datos reales se gana más que con cualquier ajuste. Dani os cuenta ahora los riesgos."

### Dani · 8. Riesgo mínimo. Y aun así, con cuidado (1:00)
"Según el Reglamento Europeo de IA, nuestro sistema es de riesgo mínimo: no decide nada sobre personas, solo lee cartas. Aun así, el riesgo real existe y es técnico: que lea mal una carta sin avisar y el usuario se fíe. Por eso tomamos tres medidas, y las tres se ven en la app. Es solo para mayores de 18, con una insignia. Es sin dinero real: sirve para aprender probabilidades, no para apostar. Y si el modelo duda, no recomienda nada, y abajo siempre hay un aviso de que la IA puede equivocarse."

### Dani · 9. Nuestras fotos, sin datos de nadie (1:00)
"En cuanto al RGPD, las fotos son nuestras, pero aun así las revisamos. 34 tenían la ubicación GPS guardada y la borramos. En las fotos no aparece ninguna persona: la única en la que salía alguien reconocible, la s01_001, la excluimos. Las 107 fotos etiquetadas no están en GitHub: la carpeta de datos está en el .gitignore. Para ser honestos, sí pasan por servicios externos: Roboflow para etiquetar y Colab para entrenar, y el uso es solo académico."

### Dani · 10. Cómo trabajamos (1:10)
"Nuestro flujo tiene cinco pasos: etiquetamos en Roboflow, entrenamos en Colab con GPU, comparamos cada versión en MLflow, lo empaquetamos todo en Docker para que se pueda reproducir, y la app web la hicimos con Gradio.
A la derecha está cómo evolucionó el modelo. La primera columna es el mAP50-95 en nuestras fotos de validación; las otras dos son lo que le importa al jugador: cuántas de las 23 fotos lee enteras y en cuántas se equivoca sin avisar. El baseline empieza en 0,18 y no acierta ninguna foto. La mejora 1 sube el mAP, pero se equivoca más. Con la 2 llega el gran salto, y con la 3 entrenamos a 960 píxeles. La 4 la descartamos. Y la 5 es la elegida: 0,37 y 7 fotos de 23. En el test final, que vemos luego, llega a 0,894 de mAP50. Julen."

### Julen · 11. YOLO ve. El código decide. (0:50)
"Algo importante: YOLO solo ve. Detecta esquinas y nada más. Lo que viene después es código nuestro: unas reglas comprueban que lo que ve tiene sentido, se calcula la probabilidad y se propone la jugada.
Las reglas aprovechan que en una baraja no hay cartas repetidas. Si dos clases chocan en la misma esquina, si salen más esquinas de las posibles o si aparece un 6 o un 9 dudoso, la app no recomienda nada y pide volver a enfocar. Probamos una quinta regla, pero la desactivamos porque quitaba cartas reales. ¿Y por qué YOLO y no DETR? Lo medimos: 71 milisegundos por imagen frente a 654. Para vídeo en directo, solo YOLO llega. Dani, el alcance."

### Dani · 12. Qué hace y qué no (1:00)
"Siendo claros con lo que hace y lo que no. Lee las 52 cartas en foto y en vídeo, a unos 16 fotogramas por segundo en CPU. Separa tu mano de la mesa, calcula la probabilidad y propone la jugada en póker y en blackjack. Y si duda, lo dice.
Lo que no hace: no cuenta fichas ni apuestas. No sirve para cualquier baraja, solo para las que ha visto. No corre dentro del móvil: el móvil solo hace de cámara y el cálculo lo hace el portátil. Y necesita la mesa en la mitad de arriba de la imagen. Julen os enseña cómo le fue en el test."

### Julen · 13. 1.468 imágenes que nunca había visto (1:30)
"El test final. Lo ejecutamos una sola vez, al final, con el modelo ya elegido. Son 84 fotos originales de las sesiones 1 a 3 más 1.384 variantes de esas mismas fotos con aumento de datos: luz, desenfoque, giros, ruido y sombras. En total, 1.468 imágenes que el modelo nunca había visto.
En las 84 originales, el mAP50 es 0,894: detecta bien las esquinas. Con las variantes baja a 0,839, así que aguanta. Pero lo que importa es la foto entera: lee bien todas las cartas en el 51 %, 43 de 84. Nuestro objetivo era el 80 %, y no llegamos. Lo decimos claro. Se equivoca sin avisar en el 11,9 % de las fotos. Y hay cero confusiones entre el 6 y el 9, gracias a la regla R4."

### Julen · 14. Ve un 3♣. Dice 5♣. (1:30)
"Este es un error real del test. La carta es un 3 de tréboles, y el modelo lee un 5 de tréboles en las dos esquinas. Como las dos coinciden, ninguna regla puede sospechar: es un error silencioso, el peor que hay.
¿Por qué pasa? Por dos motivos. El primero, el salto de dominio: entrenó sobre todo con cartas sintéticas, y nuestras fotos tienen otra luz, otro fondo y otro móvil. El segundo, que usamos dos barajas con diseños distintos, la Fournier de Julen y la de Dani, mezcladas en las fotos.
La parte buena: de los 41 fallos del test, en 31 la app avisó con un 'vuelve a enfocar' en vez de mentir. Tres de cada cuatro. Y ahora, en directo."

### Julen y Dani · 15. Ahora, en directo. (4:00)
[Antes de empezar: la app abierta en localhost:7860 y el Pixel conectado por USB. Si la cámara falla, plan B: la cámara por wifi; plan C: pasar a la diapositiva 16.]
**Julen (póker, 2:30), mientras Dani reparte:** "El Pixel hace de webcam y la app corre en este portátil. Elegimos póker. Dani pone dos cartas abajo: son nuestra mano. [Esperar la lectura.] Ahora el flop arriba. [Esperar.] Fijaos en el marcador: lee las cartas, separa mano y mesa y nos da la probabilidad de ganar y la jugada. Si pulsamos '¿Por qué?', explica de dónde sale la recomendación. [Pulsar y leer en voz alta una frase.] Y si movemos una carta o tapamos media esquina, la app no se la juega: pide volver a enfocar."
**Dani (blackjack, 1:30), mientras Julen reparte:** "Cambiamos a blackjack. Julen pone mis dos cartas y la carta visible del crupier. [Esperar.] La app suma la mano, calcula el riesgo de pasarse y propone la jugada según la estrategia básica. Si la jugada no está clara para el modelo, otra vez: prefiere callarse."

### Dani · 16. Un acierto y un fallo (1:00)
"Por si la demo en directo no sale como queremos, aquí están los dos vídeos grabados. A la izquierda, un acierto: lee flop, turn y river y propone pasar con un 34 %, que es lo que habéis visto al principio. A la derecha, un fallo, y lo enseñamos a propósito: ve un as con tres esquinas, cosa imposible, y duda entre un 6 y un 9. En vez de inventarse una jugada, pide volver a enfocar. Así es como queremos que falle."

### Julen y Dani · 17. Mejor callar que mentir. (1:00)
**Julen (0:30):** "Si tuviéramos que quedarnos con una cosa: un mAP de 0,96 en el laboratorio no significaba nada con nuestras fotos. Lo que movió el resultado fueron datos reales, y medir lo que le importa al jugador, no solo el mAP."
**Dani (0:30):** "Y la segunda: mejor callar que mentir. Una app que a veces dice 'no estoy seguro' es más útil que una que siempre contesta. Por eso medimos el test una sola vez y contamos también lo que no salió. Muchas gracias. ¿Preguntas?"

## 3. Preguntas probables

### Datos y particiones
**¿Por qué entrenáis con imágenes sintéticas y no con fotos vuestras?**
Etiquetar 52 clases a mano lleva mucho tiempo: el dataset público trae 10.100 imágenes ya etiquetadas. Nuestras fotos (107) las reservamos para medir, porque son las que se parecen al uso real. La mejora 2 mete fotos reales nuevas en el entrenamiento, de sesiones distintas (s05 en adelante).

**¿Cómo evitáis fugas de datos entre entrenamiento y test?**
Las particiones van **por sesión**: una sesión es el mismo sitio, fondo y luz. Las variantes de una foto (girada, oscura, desenfocada) nunca se reparten entre conjuntos. s04 sirve para elegir modelo y s01-s03 es el test. El script de la mejora 2 descarta cualquier foto de s01-s04, y hay un test automático que lo comprueba.

**¿Qué son las "variantes" de la diapositiva 5?**
La misma foto girada, oscurecida o desenfocada. Miden la robustez, pero no son fotos nuevas: la métrica principal usa solo las originales (23 de val y 84 de test).

**¿Por qué no voltear las imágenes al entrenar?**
Una carta reflejada en espejo no existe: el índice saldría al revés y el modelo aprendería algo falso. Por eso `fliplr=0` y `flipud=0`.

### Modelo y resultados
**¿Por qué YOLO y no DETR?**
Lo medimos en nuestra CPU con los dos preentrenados: YOLO26n tarda 71 ms por imagen y RT-DETR-l 654 ms, unas 9 veces más, con 13 veces más parámetros. La entrada es vídeo en tiempo real y no tenemos GPU para usar la app, así que YOLO. No entrenamos DETR: es trabajo futuro con GPU.

**¿Por qué el mAP es 0,96 en el dataset público y 0,04 con vuestras fotos?**
Es el **salto de dominio**: cartas sintéticas limpias frente a fotos reales con sombras, fondos y ángulos. Además, nuestras fotos son 720 × 1280 y a 640 px las esquinas quedan diminutas. Solo con evaluar a 960 px se multiplica por 5 (0,179). No es un fallo de etiquetas: lo revisamos.

**¿Por qué evaluáis a 960 y no a 640?**
Lo medimos: 0,038 a 640, 0,179 a 960 y 0,176 a 1280, y a 1280 cae la val pública aumentada (0,78 → 0,61). 960 es el mejor equilibrio.

**Si la mejora 1 sube el mAP, ¿por qué decís que no mejora?**
Sube el mAP (0,179 → 0,194), pero las fotos totalmente correctas siguen en 0 y los errores silenciosos con reglas suben del 30 % al 39 %. Está más segura de sí misma: salta menos veces una regla y responde más, sin acertar más. El mAP mide cajas; al jugador le importa la foto entera. Por eso fijamos la medida del caso de uso antes de entrenar.

**¿Por qué se eligió la mejora 1 en su momento?** (después la superaron las mejoras 2, 3 y 5; la 5 es la elegida)
Porque el criterio lo fijamos **antes** de ver los resultados (mAP50-95 en val propia, luego val pública aumentada, luego FPS). Cambiarlo después sería ajustar el criterio al resultado. Lo contamos con honestidad y la mejora 2 se compara también con el caso de uso.

**¿Qué es la mejora 2?**
Ajuste fino desde la mejora 1 con las sintéticas más 126 fotos reales nuevas (s05-s10, fondos y luces distintas, muchos 6 y 9), en Colab con GPU. Solo cambian los datos, para que la comparación sea limpia.

**¿Por qué girar las fotos (mejora 4) empeoró el modelo?**
Al girar, Ultralytics gira la caja y la vuelve a enderezar, y queda más grande que la esquina real. El modelo encuentra las cartas igual (mAP50 0,9998) pero con cajas holgadas, y el mAP50-95 cae (0,362 → 0,340). Por eso la mejora 5 no usa giros ni perspectiva.

**¿Y predecir a 1280 px sin reentrenar?**
Empata en mAP (0,365 frente a 0,362) y va a 10,6 FPS. En el caso de uso se calla menos pero los errores silenciosos pasan del 13 % al 35 %, y ese es el error que más nos importa. Descartado.

**¿Qué es la mejora 5 y por qué la elegís si tiene más errores silenciosos?**
Parte de la mejora 3 y cambia las 5 copias idénticas de cada foto propia por la original más 20 variantes (desenfoque, ruido, luz, escala…), sin giros. Gana en el criterio que fijamos antes de entrenar (val propia 0,362 → 0,370; pública aumentada 0,793 → 0,795) y va igual de rápida. En el caso de uso acierta 7/23 en vez de 5/23, pero se equivoca sin avisar en 5 fotos en vez de 3. Con 23 fotos, 2 fotos son poca muestra, y cambiar el criterio después de ver el resultado sería hacer trampa. Lo contamos como coste.

**¿Un mAP50-95 de 0,37 es bueno?**
No hay una cifra universal. Como referencia, el YOLO26n que usamos da 0,409 en COCO y el más grande de la familia, 0,575 (documentación de Ultralytics). En un dataset propio se suele tomar más de 0,5 como bueno, pero es una costumbre, no un estándar. En nuestras fotos el **mAP50 es 0,81**: encontramos las cartas y acertamos la clase. El mAP50-95 baja a 0,37 porque detectamos **esquinas**, que son objetos de pocos píxeles: un desvío pequeño baja mucho el solape y el mAP50-95 lo castiga en los umbrales altos (hasta 0,95). Para jugar importa la clase, no la caja exacta, y eso lo medimos con el caso de uso. En la val pública damos 0,947.

**¿Qué salió en el test?**
Con las 84 fotos originales de s01-s03: precisión 0,866, recall 0,823, mAP50 0,894 y mAP50-95 0,405. Acierta del todo 43 de 84 fotos (51 %), lejos del 80 % que nos pusimos. Con las reglas, los errores silenciosos bajan del 48 % al 12 % y no hay confusiones 6↔9. En las 1384 variantes el mAP50-95 baja a 0,355.

**¿Por qué en el test acierta más que en validación (51 % frente a 30 %)?**
Las fotos tienen casi las mismas cartas de media (3,9 frente a 3,8), así que no son más fáciles por eso. La validación es una sola sesión difícil (s04, el fondo de la silla) con 23 fotos; el test reúne 3 sesiones y 84 fotos. La cifra del test es más fiable. Y el mAP50 es casi igual en los dos (0,894 y 0,886): el modelo no está ajustado a la validación.

**Enseñadnos un error.**
s03_021: el 3♣ se lee como 5♣ **en las dos esquinas**. Como coinciden, ninguna regla puede sospechar: es un error silencioso. En s03_012, en cambio, una esquina dice 10♣ y la otra 9♣, la regla R1 lo ve y la app pide otra foto. Las imágenes están en `reports/test/`.

**¿Por qué el test solo una vez?**
Si miras el test para decidir, dejas de medir cómo funciona con fotos nuevas: el test se convierte en otra validación y el resultado sale optimista. Elegimos con la validación (s04) y el test se mira una vez al final.

**¿Cuánto tarda en CPU? ¿Llega a tiempo real?**
La inferencia a 960 px son 63 ms (15,8 FPS) en PyTorch con la CPU libre, medida con la mejora 3. La mejora 5 tiene la misma arquitectura: medidas seguidas el mismo día dan 10,0 y 9,9 FPS, con el portátil más lento; el objetivo era ≥ 3 FPS. Con la mejora 1 probamos ONNX y OpenVINO: misma precisión, pero en nuestra máquina no son más rápidos que PyTorch (13,1 y 9,8 FPS frente a 14,5).

### Lógica y producto
**¿Qué hacen las reglas R1-R5?**
Usan que una baraja no tiene cartas repetidas. R1: si dos clases se solapan en la misma esquina, se queda la de más confianza y avisa. R2: junta las esquinas de la misma clase en una carta. R3: avisa si una carta tiene más de 2 esquinas. R4: avisa si sale un 6 o un 9 con confianza menor que 0,6. Con cualquier aviso la app no recomienda y dice "vuelve a enfocar": convierten errores silenciosos en abstenciones. R5 (esquina contradictoria) la probamos y la desactivamos, porque en `s04_001` quitó una Q♥ real.

**¿Por qué "mejor callar que mentir"?**
El error de mayor impacto es una recomendación equivocada dicha con seguridad: el usuario no puede saber que está mal. Una abstención molesta, pero no engaña.

**¿Cómo sabéis que la lógica de póker y blackjack está bien?**
Con probabilidades conocidas (AK del mismo palo gana ~67 % contra una mano al azar), la tabla de estrategia básica contrastada celda a celda con BlackjackInfo, y 92 tests automáticos.

**¿Cómo calculáis la probabilidad de ganar sin ver las cartas de los rivales?**
No las vemos: las simulamos (Monte Carlo). Quitamos de la baraja las cartas que se ven, repartimos al azar 2 cartas a cada rival y completamos la mesa, y miramos quién gana (un empate cuenta como media victoria). Lo repetimos 2.000 veces: el porcentaje de victorias es la probabilidad (la *equity* de las calculadoras de póker). Ejemplo: AK del mismo palo contra 1 rival, ~67 %, como en las tablas. Con más rivales baja, porque hay más manos que pueden ganarte. Error con 2.000 simulaciones: ~±1 %. **Límite:** supone que los rivales tienen cualquier mano; no interpreta sus apuestas ni ve las cartas de quien se retira.

**¿Qué hace la votación entre fotogramas?**
Una carta o un aviso solo cuenta si aparece en 3 de los últimos 5 fotogramas. En un vídeo nuestro baja los cambios de salida de 23 a 15 y los avisos de 13 a 8. A cambio, una carta nueva tarda ~3 fotogramas en aparecer.

### Ética y riesgo
**¿Qué nivel de riesgo tiene según el RIA?**
Riesgo mínimo: no es práctica prohibida, no está en el anexo III y no entra en las obligaciones de transparencia. Como desarrollo sin comercializar queda fuera del reglamento (art. 2.8). Aun así: no recomendar con dudas, aviso de que la IA puede equivocarse, sin dinero real y solo para mayores de edad; todo ello ya se ve en la app (insignias "+18" y "Sin dinero real" y aviso al pie).

**¿No es una herramienta para hacer trampas?**
Está pensada para aprender probabilidades y como ayuda de accesibilidad, no para casinos: no usamos dinero real y la app es solo para mayores de edad. Usarla en un casino iría contra sus normas, igual que contar cartas de cabeza.

**¿Y la privacidad de vuestras fotos?**
Quitamos el GPS, no salen personas identificables y las fotos propias no se publican en el repositorio. Se reproduce todo con el dataset público y las instrucciones del README.

### Proceso
**¿Qué haríais con más tiempo?**
Más fotos reales etiquetadas (es lo que más mueve el resultado), un modelo más grande o RT-DETR con GPU, y la app móvil con lectura en voz alta.

**¿Cómo os habéis repartido el trabajo?**
Lo hemos hecho todo en pareja: decisiones, código, entrenamientos e informe. Los dos hicimos y etiquetamos fotos, cada uno con su baraja. Las mejoras 2 a 4 se entrenaron con la cuenta de Colab de Julen y la 5 con la de Dani, porque se agotó la cuota de GPU. Por eso los dos sabemos explicar todo el flujo.

**¿Qué ha sido lo más difícil?**
Aceptar que un mAP de 0,96 no significaba nada en nuestras fotos, y medir lo que importa al usuario (fotos correctas, abstenciones y errores silenciosos) en lugar de quedarnos con el mAP.
