# Defensa: guion y preguntas probables

> Material para ensayar, no para entregar.

Presentación: 15-20 min (objetivo ~18:30) + preguntas. Ritmo: ~130 palabras por minuto. Las notas completas de cada diapositiva están en el pptx (notas del orador) y en `presentacion/notas.js`.

## 1. Guion cronometrado (21 diapositivas)

Hilo: "de un modelo casi perfecto en el laboratorio a uno que funciona en una mesa real".

| # | Diapositiva | Habla | Tiempo | Idea clave |
|---|---|---|---|---|
| 1 | Portada | Julen | 0:20 | Quiénes somos y qué es All-In Vision |
| 2 | Índice | Julen | 0:20 | Cinco bloques: problema, datos y enfoque, resultados, app y demo, cierre |
| 3 | ¿Qué probabilidad tienes de ganar? | Julen | 0:50 | Calcularlo de cabeza es difícil; el móvil lo hace |
| 4 | El móvil ve, el código decide | Julen | 0:50 | YOLO solo ve; reglas R1-R4 y juego son código sin IA |
| 5 | Antes de entrenar, fijamos qué es acertar | Dani | 0:50 | Éxito = >= 80 % de fotos correctas y >= 3 FPS; peor error 6↔9 |
| 6 | Datos: sintéticas y nuestras | Dani | 1:00 | Particiones por sesión; la mejora 2 metió 126 fotos reales s05-s10, nunca s01-s04 |
| 7 | YOLO frente a DETR | Dani | 0:40 | 71 ms frente a 654 ms en CPU: tiempo real, YOLO |
| 8 | Cómo trabajamos | Dani | 0:40 | Docker, MLflow, Colab (mejoras 2 a 5), Git/GitHub; todo en pareja (Colab: m2-m4 Julen, m5 Dani) |
| 9 | Baseline | Julen | 0:50 | Salto de dominio: 0,959 → 0,038; a 960 px, 0,179 |
| 10 | Mejora 1 | Julen | 0:40 | Solo `scale`; 0,179 → 0,194 pero 0 fotos correctas |
| 11 | Mejor callar que mentir | Julen | 0:50 | Con reglas, errores silenciosos 100 % → 30 % |
| 12 | Mejora 2: fotos reales | Julen | 1:10 | mAP 0,350; errores silenciosos 13 %; 2/23 correctas; 6↔9 en 0 |
| 13 | Curva callar o equivocarse | Julen | 0:40 | El umbral solo cambia cómo falla; nos quedamos en 0,25 |
| 14 | Lo que no funcionó | Dani | 1:10 | R5, TTA, giros (mejora 4) y 1280, cada uno con su lección; mejora 5 elegida (val propia 0,370; 7/23 correctas, pero 5 errores silenciosos frente a 3) |
| 15 | Lógica del juego | Dani | 0:40 | Monte Carlo, estrategia básica contrastada, Hi-Lo, 92 tests |
| 16 | La app | Dani | 0:50 | Webcam del Pixel por USB (o móvil por wifi) + portátil sin internet; lobby de casino, blackjack que resuelve la mano (S17), "¿Por qué?", voz |
| 17 | Demo en directo | Julen y Dani | 2:30 | Póker con la webcam del Pixel por USB, explicación y tabla, blackjack con resolución; plan B: móvil por wifi con https y, si falla todo, vídeo y capturas |
| 18 | Vídeo: acierto y fallo | Dani | 0:50 | El fallo acaba en "vuelve a enfocar" |
| 19 | Test final y FPS | Julen | 1:10 | Una sola vez, con la mejora 5: mAP50 0,894, 43/84 fotos correctas (51 %), errores silenciosos 12 % (48 % sin reglas), 0 confusiones 6↔9; FPS 15,8 (misma arquitectura que la mejora 3, medidas seguidas: 10,0 frente a 9,9) |
| 20 | Riesgo mínimo según el RIA | Dani | 0:40 | Riesgo mínimo; 3 medidas |
| 21 | Lo que hemos aprendido | Julen | 0:50 | Datos reales · callar antes que mentir · test una vez |
| | **Total** | | **~18:20** | Deja ~1:40 de margen sobre 20 min |

**Reparto aproximado:** Julen ~9:45 (diapositivas 1-4, 9-13, 19, 21 y la mitad de la demo), Dani ~8:35 (5-8, 14-16, 18, 20 y la otra mitad de la demo). En palabras de notas: ~2.400 en total (~18:25 a 130 ppm).

**Relevo:** Julen 1-4 → Dani 5-8 → Julen 9-13 → Dani 14-16 → Julen y Dani 17 → Dani 18 → Julen 19 → Dani 20 → Julen 21. Cada uno debe poder contar también las diapositivas del otro (el profesor puede preguntar a cualquiera).

**Ensayo:** cronometrar 2 veces entera. Si pasa de 20 min, recortar primero la 8, la 14 y la 15, nunca la 11, la 12 ni la demo.

## 2. Preguntas probables

### Datos y particiones
**¿Por qué entrenáis con imágenes sintéticas y no con fotos vuestras?**
Etiquetar 52 clases a mano lleva mucho tiempo: el dataset público trae 10.100 imágenes ya etiquetadas. Nuestras fotos (107) las reservamos para medir, porque son las que se parecen al uso real. La mejora 2 mete fotos reales nuevas en el entrenamiento, de sesiones distintas (s05 en adelante).

**¿Cómo evitáis fugas de datos entre entrenamiento y test?**
Las particiones van **por sesión**: una sesión es el mismo sitio, fondo y luz. Las variantes de una foto (girada, oscura, desenfocada) nunca se reparten entre conjuntos. s04 sirve para elegir modelo y s01-s03 es el test. El script de la mejora 2 descarta cualquier foto de s01-s04, y hay un test automático que lo comprueba.

**¿Qué son las "variantes" de la diapositiva 6?**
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
**¿Qué hacen las reglas R1-R4?**
Usan que una baraja no tiene cartas repetidas: si la misma esquina tiene dos clases, si salen más esquinas de una carta de las posibles, o si una carta ya jugada vuelve a aparecer, la app no recomienda y dice "vuelve a enfocar". Convierten errores silenciosos en abstenciones.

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
