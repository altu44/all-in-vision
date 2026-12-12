# Definiciones previas: All-In Vision

Decididas por Julen y Dani **antes de entrenar**, el 2026-12-10. Sirven para saber qué problema resolvemos y cómo vamos a juzgar si el modelo funciona.

## 1. Entrada

Imagen en **tiempo real** de la cámara del móvil (una aplicación móvil) que muestra las cartas en juego sobre la mesa. El detector trabaja **fotograma a fotograma**: cada fotograma del vídeo es una imagen.

## 2. Objetivo

Detectar qué cartas hay en juego (de las 52 de la baraja francesa) y dónde está cada una. Con eso, la lógica del juego calcula:

- **Póker:** la mano del jugador y las cartas comunitarias. La fase (flop, turn, river) se deduce del número de cartas comunitarias.
- **Blackjack:** la suma de la mano del jugador y la del crupier.

YOLO solo hace la parte de visión. Las probabilidades, la suma y la estrategia son código aparte.

## 3. Condiciones

**Dentro del alcance:**
- Luz de interior normal.
- Cartas solapadas en parte.
- Cámara algo inclinada.
- **Vídeo en directo**: es un requisito importante, así que el detector tiene que ir lo bastante rápido para seguir la partida.

**Fuera del alcance (mejoras futuras):**
- Fichas: contarlas o leer la apuesta.

## 4. Decisión del usuario

- **Póker:** ver su probabilidad de ganar y la apuesta recomendada en cada momento de la mano.
- **Blackjack:** ver su suma y la del crupier, y decidir si pide carta o se planta.

## 5. Error de mayor impacto

**Confundir una carta con otra**, sobre todo **un 6 con un 9** o al revés. Girados 180° se parecen mucho (ver `docs/ficha_dataset.md`, apartado 4.5). Una confusión así da un cálculo equivocado con total seguridad y el usuario no se entera.

La lógica marca "6/9 dudoso" por debajo de conf 0,6 y pide volver a enfocar (R4, ver `docs/logica_juego.md`).

No detectar una carta es menos grave: se nota que falta y se puede volver a enfocar.

## 6. Medida de éxito

**Umbral: 80 %.**

| Medida | Qué mide | Objetivo |
|---|---|---|
| **Fotos totalmente correctas** (medida del caso de uso) | % de las 84 fotos propias del test (sesiones s01-s03) en las que se detectan **todas** las cartas y **ninguna** con la clase equivocada | **≥ 80 %** |
| mAP50 | Calidad general del detector (la métrica estándar de YOLO) | Se informa para comparar YOLO y DETR |
| Precisión y recall | Cuántas detecciones son correctas y cuántas cartas se encuentran | Se informa |
| Confusiones 6↔9 | Cuántas veces se confunde un 6 con un 9 o al revés | Se informa aparte, por ser el error de mayor impacto |
| Velocidad | Fotogramas por segundo (FPS) | **≥ 3 FPS**. Con la votación entre fotogramas (una carta cuenta si sale en 3 de los últimos 5), a 3 FPS una carta nueva aparece en 1 segundo, que basta para seguir una partida de cartas: las jugadas van a ritmo de segundos, no de décimas |
