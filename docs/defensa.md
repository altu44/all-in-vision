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
| 7 | 0,18 → 0,37 | Dataset | Julen | 1:00 | El salto lo dieron 126 fotos reales (m2: 0,19 → 0,35) |
| 8 | Riesgo mínimo. Y aun así, con cuidado | Riesgos (2 min) | Dani | 1:00 | RIA: riesgo mínimo; +18, sin dinero real, si duda no recomienda |
| 9 | Nuestras fotos, sin datos de nadie | Riesgos | Dani | 1:00 | RGPD: GPS borrado en 34 fotos, s01_001 excluida, fotos fuera de GitHub |
| 10 | Cómo trabajamos | Flujo | Dani | 0:50 | Roboflow → Colab → MLflow → Docker → Gradio (la app web). Evolución del modelo (mAP50-95 en val propia / fotos bien de 23 / errores silenciosos): baseline 0,179 / 0 / 30,4 %, m1 0,194 / 0 / 39,1 %, m2 0,350 / 2 / 13,0 %, m3 0,362 / 5 / 13,0 %, m4 0,340 descartada, m5 0,370 / 7 / 21,7 % (elegida); test 0,894 mAP50; todo en pareja (Colab: m2-m4 Julen, m5 Dani) |
| 11 | YOLO ve. El código decide. | Flujo | Julen | 0:50 | Cámara → YOLO → reglas → probabilidad → jugada; R1-R4 activas y R5 probada y desactivada; YOLO 71 ms frente a DETR 654 ms |
| 12 | Qué hace y qué no | Alcance (4 min) | Dani | 1:00 | ~16 FPS en CPU; no cuenta fichas, no sirve para cualquier baraja, el móvil es solo la cámara |
| 13 | 1.468 imágenes que nunca había visto | Alcance | Julen | 1:30 | Test una vez con la mejora 5: 84 originales + 1.384 variantes; mAP50 0,894 en las originales (0,839 en las variantes), 51 % de fotos enteras (objetivo 80 %), 11,9 % de errores silenciosos, 0 confusiones 6↔9 |
| 14 | Ve un 3♣. Dice 5♣. | Alcance | Julen | 1:30 | Error silencioso y por qué: salto de dominio y dos barajas; 31 de 41 fallos avisan |
| 15 | Ahora, en directo. | Demo (5 min) | Julen y Dani | 4:00 | Póker con la webcam del Pixel por USB, "¿Por qué?", blackjack; plan B wifi, plan C vídeos |
| 16 | Un acierto y un fallo | Demo | Dani | 1:00 | Los vídeos grabados: el fallo acaba en "vuelve a enfocar" |
| 17 | Mejor callar que mentir. | Reflexión (1 min) | Julen y Dani | 1:00 | Diapositiva de fondo: datos reales, callar antes que mentir, test una sola vez |
| | **Total** | | | **~19:40** | Deja ~0:20 de margen sobre 20 min |

**Reparto aproximado:** Julen ~9:30 (1-2, 6-7, 11, 13-14, la mitad de la demo y de la reflexión), Dani ~10:10 (3-5, 8-10, 12, 16, la otra mitad de la demo y de la reflexión).

**Relevo:** Julen 1-2 → Dani 3-5 → Julen 6-7 → Dani 8-10 → Julen 11 → Dani 12 → Julen 13-14 → Julen y Dani 15 → Dani 16 → Julen y Dani 17. Cada uno debe poder contar también las diapositivas del otro (el profesor puede preguntar a cualquiera).

**Ensayo:** cronometrar 2 veces entera. Si pasa de 20 min, recortar primero la demo en directo (dejar la 16) y la 10, nunca la 2, la 13 ni la 14.

## 2. Preguntas probables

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
