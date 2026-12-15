# Lógica del juego

## Entrada y flujo

La entrada es **vídeo en tiempo real** de la cámara del móvil, procesado **fotograma a fotograma**. Cada fotograma sigue este camino:

`detector YOLO → desde_yolo → limpiar (R1-R4) → zonas (abajo = jugador, arriba = mesa o crupier) → juego`

El código está en `src/cartas.py`, `src/poker.py`, `src/blackjack.py` y `src/predecir.py` (une todo). Cada esquina visible de una carta es una caja de YOLO.

## Reglas de la baraja (`limpiar`)

| Regla | Qué hace | Por qué |
| --- | --- | --- |
| R1 | Entre dos cajas solapadas de clase distinta se queda la de más confianza | La NMS de YOLO es por clase (`agnostic_nms=False` por defecto en `predict`) y deja pasar "AH y AD" en la misma esquina |
| R2 | Las cajas de una misma clase son una sola carta | Con una baraja no se repiten cartas |
| R3 | Avisa si una carta tiene más de 2 esquinas | Una carta enseña como mucho 2 esquinas |
| R4 | Avisa "6/9 dudoso" si un 6 o un 9 tiene conf < 0,6 | Confundir 6 y 9 es el error de mayor impacto (`docs/definiciones.md`, apartado 5) |

Si hay algún aviso, la app muestra "vuelve a enfocar" y no calcula la recomendación.

**Límite:** las reglas no corrigen un error de una sola caja con una clase plausible. Lo comprobamos con la foto `s04_001` de la val propia: el baseline vio 7D, QD y 5C donde había 4C, 4D, QH, 7C y JC, y ninguna regla saltó. Tampoco se emparejan las dos esquinas de una misma carta.

## Votación entre fotogramas

En vídeo YOLO cambia de opinión de un fotograma a otro (una carta aparece y desaparece, un aviso R1 sale una sola vez) y la app parpadeaba entre "vuelve a enfocar" y una recomendación. `Votacion(n, k)` (en `src/cartas.py`) guarda los últimos `n` fotogramas ya limpiados y solo deja pasar una carta, o un aviso, si aparece en al menos `k` de ellos. De cada carta estable se usa su detección más reciente (centro actual).

Se controla con `--votos N/K` en `predecir.py` (por defecto `5/3`; `1/1` = sin votación). **Coste:** con 5/3 una carta nueva tarda 3 fotogramas en aparecer (~0,7 s a 4 FPS), y una que desaparece tarda en irse hasta que salen de la ventana.

## Póker

Texas Hold'em con una baraja. La probabilidad de ganar se calcula con Monte Carlo (reparte al azar el resto de la mesa y las manos de los rivales); un empate entre k jugadores cuenta 1/k.

Recomendación (`recomendar`): se compara la probabilidad con el reparto justo `1/(rivales+1)` y con los pot odds. Se sube si `prob >= 1,5 × justo`. **Límite:** no es teoría de juegos ni modela a los rivales.

## Blackjack

6 barajas, el crupier se planta con 17 blando (S17), se puede doblar con 2 cartas y tras separar (DAS), sin rendición. La jugada sale de la estrategia básica. El contador Hi-Lo usa la cuenta real (cuenta / barajas que quedan, con un mínimo de 0,5 barajas).

Tabla de blackjack contrastada el 2026-12-12 con:
- [BlackjackInfo, motor de estrategia básica](https://www.blackjackinfo.com/blackjack-basic-strategy-engine/?numdecks=6&soft17=s17&dbl=all&das=yes&surr=ns&peek=yes) con nuestras reglas exactas (6 barajas, S17, doblar con 2 cartas, DAS, sin rendición): coinciden todas las celdas.
- [Wizard of Odds, 4-8 barajas](https://wizardofodds.com/games/blackjack/strategy/4-decks/) (S17 con rendición): sin rendición coincide en todo; las celdas de rendir (15 vs 10; 16 vs 9, 10, A) pasan a pedir, como en la nuestra.
- [Wikipedia, Blackjack](https://en.wikipedia.org/wiki/Blackjack) (tabla H17): difiere en 11 vs A, A7 vs 2 y A8 vs 6, justo las celdas que cambian de S17 a H17.

## Cómo ejecutarlo

Dentro del contenedor (con `docker compose up -d`):

```bash
docker compose exec jupyter python /proyecto/src/predecir.py --fuente /proyecto/data/video.mp4 --juego poker

# Guardar el vídeo anotado (cajas de YOLO + texto de las reglas) para la demo
docker compose exec jupyter python /proyecto/src/predecir.py --fuente /proyecto/data/video.mp4 --juego poker --guardar /proyecto/data/propias/demo/salida.webm
```

`--fuente` puede ser un vídeo, una foto o `0` (webcam). Solo imprime cuando cambian las cartas o los avisos, y al final muestra los FPS medios. Opciones: `--pesos`, `--imgsz`, `--rivales`, `--max-fotogramas`, `--simulaciones`, `--votos`.

Tests (también valen dentro del contenedor):

```bash
python -m unittest discover -s tests -v
```
