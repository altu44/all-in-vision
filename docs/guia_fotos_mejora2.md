# Guía de fotos para la mejora 2 (13-dic)

Para Julen y Dani. Objetivo: **60-100 fotos nuevas** que se parezcan al uso real, pero con variedad. Servirán para el ajuste fino de la mejora 2.

Tiempos aproximados: fotos ~1 h; etiquetado ~1-2 min por foto (repartidlo entre los dos).

## 1. Sesiones
- [ ] Sesiones nuevas **s05, s06, s07...** (una sesión = mismo sitio, fondo y luz). **Nunca** reutilizar s01-s04.
- [ ] 3-5 sesiones con **fondos distintos**: madera, tela, mantel de colores, sofá, suelo.
- [ ] **Luces distintas**: día, lámpara cálida, poca luz.

## 2. Reglas de las fotos
- [ ] **Sin personas, caras, manos ni objetos personales.**
- [ ] Móvil **en vertical**, como las anteriores (720x1280 o más).

## 3. Qué fotografiar
- [ ] 2-7 cartas por foto, **en abanico/solapadas** y **sueltas**.
- [ ] Jugadas reales de **póker** (2 cartas del jugador + mesa) y **blackjack** (jugador abajo, crupier arriba), como en la app.
- [ ] **Muchos 6 y 9**, en ambos sentidos (también girados 180°).
- [ ] Los pares que más se confunden: **AH/AD** y **3D/2D**.
- [ ] Algunas fotos **de lejos** (cartas pequeñas) y **en ángulo**.
- [ ] **5-10 fotos sin cartas**.
- [ ] Repartir toda la baraja: cada carta debe salir **al menos ~5 veces**.

## 4. Nombres de archivo (antes de subir a Roboflow)
- [ ] Formato `sNN_NNN.jpg`, por ejemplo `s05_001.jpg`. En la exportación saldrán como `s05_001_jpg.rf.<hash>.jpg`; el script lee la sesión del nombre.

## 5. Etiquetado en Roboflow (proyecto `all-in-vision-propia`)
- [ ] **Una caja por cada esquina visible** (el índice de rango + palo).
- [ ] Clase = rango + palo como hasta ahora (`10C`, `AH`...).
- [ ] No etiquetar esquinas tapadas **más de la mitad**.

## 6. Versión nueva en Roboflow
- [ ] **Sin Resize** y **sin aumentos** (los hace YOLO al entrenar).
- [ ] El reparto train/valid/test da igual: el script usa todo y descarta s01-s04.
- [ ] Apuntar el número de versión (la 3 tiene s01-s04; la nueva será la 4 o posterior).

## 7. Después
- [ ] Abrir `notebooks/03_mejora2_colab.ipynb` en Colab y seguirlo (coge sola la versión más reciente de Roboflow).
