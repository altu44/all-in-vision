"""Recorrido de punta a punta: vídeo/foto/webcam -> YOLO -> reglas de la baraja -> juego.

Uso (dentro del contenedor):
    python src/predecir.py --fuente video.mp4 --juego poker
"""
import argparse
import os
import time
import unicodedata
from collections import Counter
from functools import lru_cache

import blackjack
import cartas
import poker

# Coste de la votación: con 5/3 una carta nueva tarda 3 fotogramas en aparecer (~0,7 s a 4 FPS).


def _nombres(lista):
    """Clases separadas por espacios, o "-" si no hay ninguna."""
    return " ".join(c["clase"] for c in lista) or "-"


@lru_cache(maxsize=256)
def _probabilidad(mano, mesa, rivales, simulaciones, semilla):
    """Monte Carlo en caché: en vídeo las mismas cartas se repiten muchos fotogramas seguidos."""
    return poker.probabilidad_ganar(list(mano), list(mesa), rivales, simulaciones, semilla)


@lru_cache(maxsize=64)
def _jugadas(mano, mesa, simulaciones, semilla):
    """Tabla de jugadas en caché (es lo más lento de analizar_datos): en tiempo real las mismas cartas se repiten."""
    return poker.prob_jugadas(list(mano), list(mesa), simulaciones, semilla)


# Acción en infinitivo -> imperativo, para la frase que se lee en voz alta
_IMPERATIVO = {"pedir": "Pide", "plantarse": "Plántate", "doblar": "Dobla", "separar": "Separa",
               "subir": "Sube", "pasar": "Pasa", "igualar": "Iguala", "retirarse": "Retírate"}


def analizar(detecciones, juego, rivales=1, simulaciones=2000, semilla=None, votacion=None,
             bote=0, a_pagar=0):
    """Convierte las detecciones de UN fotograma en líneas de texto (sin YOLO)."""
    return analizar_datos(detecciones, juego, rivales, simulaciones, semilla, votacion,
                          bote, a_pagar)["lineas"]


def _blackjack_varias_manos(datos, manos, crupier, doblado):
    """Blackjack con el jugador separado en varias manos: cada una se evalúa por separado.

    El marcador (acción y riesgo) es el de la primera mano en juego, es decir, ni pasada ni doblada.
    """
    lineas, frases, porque = datos["lineas"], [], []
    lineas.append(f"crupier {crupier}")
    if doblado:
        # shortcut: no se sabe qué mano se dobló; se aplica a todas las de 3 cartas o más. Mejorar con una casilla por mano
        lineas.append("doblado: se aplica a las manos de 3 cartas o más")
    accion = riesgo = None
    for i, m in enumerate(manos, 1):
        total, blanda = blackjack.valor(m)
        nombres, dura = " ".join(m), " blanda" if blanda else ""
        if total > 21:
            lineas.append(f"mano {i}: {nombres} → {total}, pasada")
            frases.append(f"Mano {i}: {total}, pasada.")
        elif doblado and len(m) >= 3:
            lineas.append(f"mano {i}: {nombres} → {total}, has doblado: espera al crupier")
            frases.append(f"Mano {i}: {total}, has doblado.")
        else:
            # Regla estándar: A + 10 tras separar cuenta como 21 normal, no como blackjack (no se usa es_blackjack)
            a = blackjack.estrategia(m, crupier)
            lineas.append(f"mano {i}: {nombres} → {total}{dura}, {a}")
            frases.append(f"Mano {i}: {total}, {_IMPERATIVO[a].lower()}.")
            r = blackjack.prob_pasarse(m)
            porque.append(f"Mano {i}: con {total}{dura} contra un {crupier} la tabla dice {a}; "
                          f"si pides, te pasas con el {r:.0%} de las cartas.")
            if accion is None:
                accion, riesgo = a, r
    return {**datos, "estado": "ok", "riesgo": riesgo, "accion": accion,
            "frase": f"Tienes {len(manos)} manos contra un {crupier}. " + " ".join(frases), "porque": porque}


_RESULTADO = {"gana": ("¡ganas!", "Ganas"), "pierde": ("pierdes", "Pierdes"), "empate": ("empate", "Empate"),
              "crupier_pide": ("espera al crupier", "Espera al crupier")}


def _resolucion(datos, manos, crupier, doblado):
    """Blackjack con 2 o más cartas del crupier: la ronda se resuelve (S17) mano por mano.

    Sin acción ni riesgo: el marcador muestra la frase, que ya dice el resultado.
    """
    lineas, frases, porque = datos["lineas"], [], []
    tc = blackjack.valor(crupier)[0]
    lineas.append(f"crupier: {' '.join(crupier)} → {tc}" + (", se pasa" if tc > 21 else ""))
    for i, m in enumerate(manos, 1):
        res, expl = blackjack.resolver(m, crupier, separada=len(manos) > 1)
        doble = doblado and (len(manos) == 1 or len(m) >= 3)  # mismo criterio de "doblado" que arriba
        if doble and res in ("gana", "pierde"):
            expl += " (apuesta doblada: se paga el doble)"
        largo, corto = _RESULTADO[res]
        pref = f"mano {i}: " if len(manos) > 1 else "resultado: "
        lineas.append(pref + (expl if res == "crupier_pide" else f"{largo} ({expl})"))
        frases.append((f"Mano {i}: " if len(manos) > 1 else "") + f"{corto}: {expl.replace(': ', ', ')}.")
    sin_ultima = blackjack.valor(crupier[:-1])[0]
    porque.append("S17: el crupier pide con menos de 17 y se planta con 17 o más, también con 17 blando.")
    if tc > 21 and len(crupier) > 2 and sin_ultima < 17:
        # shortcut: se supone que la última carta detectada fue la última pedida (no sabemos el orden)
        porque.append(f"El crupier tenía {sin_ultima} y estaba obligado a pedir; sacó {blackjack.valor(crupier[-1:])[0]}"
                      " y se pasó.")
    if any(doblado and (len(manos) == 1 or len(m) >= 3) for m in manos):
        porque.append("Has doblado: la apuesta es el doble, así que se gana o se pierde el doble.")
    return {**datos, "estado": "ok", "frase": " ".join(frases), "porque": porque}


def analizar_datos(detecciones, juego, rivales=1, simulaciones=2000, semilla=None, votacion=None,
                   bote=0, a_pagar=0, doblado=False):
    """Como analizar, pero devuelve un dict con lo necesario para el marcador y la voz.

    {"lineas", "estado" (ok|aviso|esperando), "prob" (póker), "riesgo" (blackjack), "accion", "frase", "porque", "jugadas"}
    ("porque": explicación en frases para la app; no entra en "lineas", así que el vídeo no cambia)
    ("jugadas": [(nombre, probabilidad)] de la mano final al river en póker, de mayor a menor categoría; solo > 0)
    `doblado` (solo blackjack): el jugador ya dobló, no se recomienda acción.
    Con `votacion` (cartas.Votacion) solo se usan las cartas y avisos estables entre fotogramas.
    """
    lista, avisos = cartas.limpiar(detecciones)
    if votacion:
        lista, avisos = votacion.actualizar(lista, avisos)
    abajo, arriba = cartas.separar_por_zona(lista)
    mano, otras = [c["clase"] for c in abajo], [c["clase"] for c in arriba]
    resto = "mesa" if juego == "poker" else "crupier"
    lineas = [f"jugador: {_nombres(abajo)} | {resto}: {_nombres(arriba)}"]
    lineas += [f"aviso: {a}" for a in avisos]
    lineas += [f"corregida: {c['corregida']} → {c['clase']} (la otra esquina era clara)"
               for c in lista if c.get("corregida")]
    datos = {"lineas": lineas, "estado": "esperando", "prob": None, "riesgo": None,
             "accion": None, "frase": "Esperando cartas.", "porque": [], "jugadas": []}

    # Si hay avisos no nos fiamos de las cartas: no se calcula nada
    if avisos:
        lineas.append("⚠ vuelve a enfocar")
        return {**datos, "estado": "aviso", "frase": "No lo veo claro. Vuelve a enfocar."}

    if juego == "poker":
        if len(mano) != 2:
            lineas.append("esperando 2 cartas del jugador")
            return datos
        if len(otras) not in poker.FASES:
            lineas.append(f"mesa con {len(otras)} cartas: no es una fase válida")
            return datos
        prob = _probabilidad(tuple(mano), tuple(otras), rivales, simulaciones, semilla)
        accion, motivo = poker.recomendar(prob, rivales, bote, a_pagar)
        lineas += [f"fase: {poker.fase(otras)}", f"recomendación: {accion} ({motivo})"]
        frase = f"Tienes un {round(prob * 100)} por ciento de ganar. Recomendación: {_IMPERATIVO[accion].lower()}."
        justo = 1 / (rivales + 1)
        porque = [f"Ganas el {prob:.0%} de {simulaciones} partidas simuladas contra {rivales} rival(es) (Monte Carlo).",
                  f"Con {rivales} rival(es) el reparto justo es {justo:.0%}; hay ventaja clara desde {poker.VENTAJA * justo:.0%}."]
        if a_pagar > 0:
            porque.append(f"Pot odds: pagas {a_pagar:g} para llevarte un bote de {bote + a_pagar:g}, "
                          f"así que necesitas ganar al menos el {a_pagar / (bote + a_pagar):.0%}.")
        else:
            porque.append("Nadie ha apostado: pasar no cuesta nada.")
        if len(otras) == 0:
            porque.append("Outs: aún no hay mesa; se cuentan desde el flop.")
        elif len(otras) == 5:
            porque.append("Outs: en el river ya no quedan cartas por salir.")
        elif o := poker.outs(mano, otras):
            grupos = Counter(poker.NOMBRES[c] for c in o.values())
            detalle = ", ".join(f"{n} para {nombre}" for nombre, n in grupos.items())
            porque.append(f"Outs: {len(o)} cartas te mejoran ({detalle}); "
                          f"ligas alguna hasta el river el {poker.prob_ligar(len(o), otras):.0%}.")
        else:
            porque.append("Outs: ninguna carta mejora tu jugada.")
        jugadas = [(poker.NOMBRES[i], p) for i, p in reversed(list(enumerate(
            _jugadas(tuple(mano), tuple(otras), simulaciones, semilla or 0)))) if p > 0]
        return {**datos, "estado": "ok", "prob": prob, "accion": accion, "frase": frase, "porque": porque,
                "jugadas": jugadas}

    # blackjack
    if len(mano) < 2:
        lineas.append("esperando al menos 2 cartas del jugador")
        return datos
    if len(otras) == 0:
        lineas.append("esperando 1 carta del crupier (hay 0)")
        return datos
    if len(otras) > 1:
        grupos = cartas.agrupar_manos(abajo)
        return _resolucion(datos, [[c["clase"] for c in g] for g in grupos] if len(grupos) > 1 else [mano],
                           otras, doblado)
    crupier = blackjack.valor(otras)[0]  # As = 11, figuras = 10
    manos = cartas.agrupar_manos(abajo)
    if len(manos) > 1:
        return _blackjack_varias_manos(datos, [[c["clase"] for c in m] for m in manos], crupier, doblado)
    total, blanda = blackjack.valor(mano)
    lineas.append(f"jugador suma {total}{' (blanda)' if blanda else ''}, crupier {crupier}")
    if total > 21:
        lineas.append("mano pasada de 21")
        return {**datos, "estado": "ok", "riesgo": 1.0, "frase": f"Sumas {total}. Te has pasado."}
    if doblado:
        # Tras doblar solo llega una carta y se espera al crupier: ni acción ni riesgo (el marcador muestra la frase)
        lineas.append("has doblado: espera al crupier")
        return {**datos, "estado": "ok", "frase": f"Sumas {total}. Has doblado: espera al crupier.",
                "porque": ["Al doblar recibes una sola carta y no puedes pedir más."]}
    if blackjack.es_blackjack(mano):
        # Sin acción ni riesgo (como al doblar): no hay nada que decidir y el marcador muestra la frase.
        # La línea empieza por "jugada" para que app.py la ponga en negrita
        lineas.append("jugada: ¡blackjack! (paga 3 a 2)")
        porque = ["As (11) + carta de 10 con solo dos cartas suman 21 natural."]
        if crupier >= 10:  # el crupier enseña As o carta de 10
            porque.append("El crupier también podría tener blackjack (empate).")
        return {**datos, "estado": "ok", "porque": porque,
                "frase": "¡Blackjack! Ganas 3 a 2, salvo que el crupier también tenga blackjack."}
    accion = blackjack.estrategia(mano, crupier)
    lineas.append(f"jugada: {accion}")
    frase = f"Sumas {total} contra un {crupier}. {_IMPERATIVO[accion]}."
    riesgo = blackjack.prob_pasarse(mano)
    porque = [f"Si pides, te pasas con el {riesgo:.0%} de las cartas posibles.",
              f"Estrategia básica: con {total}{' blanda' if blanda else ''} contra un {crupier} del crupier, "
              f"la tabla dice {accion}."]
    return {**datos, "estado": "ok", "riesgo": riesgo, "accion": accion, "frase": frase, "porque": porque}


def _ascii(texto):
    """cv2.putText no dibuja tildes ni símbolos: se quitan (⚠ -> !!)."""
    texto = texto.replace("⚠", "!!")
    return unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()


def dibujar_texto(imagen, lineas):
    """Escribe las líneas arriba a la izquierda sobre un rectángulo negro (modifica la imagen)."""
    import cv2
    escala = imagen.shape[1] / 1000          # letra proporcional al ancho
    grosor = max(1, round(escala * 2))
    alto_linea = round(36 * escala)
    ancho = 0
    textos = [_ascii(l) for l in lineas]
    for t in textos:
        ancho = max(ancho, cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, escala, grosor)[0][0])
    cv2.rectangle(imagen, (0, 0), (ancho + 20, alto_linea * len(textos) + 10), (0, 0, 0), -1)
    for i, (l, t) in enumerate(zip(lineas, textos)):
        color = (0, 0, 255) if "vuelve a enfocar" in l else \
                (0, 255, 0) if l.startswith(("recomendación", "jugada")) else (255, 255, 255)
        cv2.putText(imagen, t, (10, alto_linea * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX,
                    escala, color, grosor, cv2.LINE_AA)


# Colores de marca en BGR (cv2)
BOSQUE, SALVIA, LILA = (50, 66, 32), (214, 222, 212), (202, 130, 152)
PETROLEO, VERDE_CLARO, ROJO = (90, 73, 16), (208, 227, 208), (74, 82, 181)


def dibujar_marcador(imagen, datos, valor_mostrado):
    """Banda inferior estilo retransmisión de TV (modifica la imagen).

    valor_mostrado: 0-1 que ocupa la barra (en vídeo se suaviza entre fotogramas).
    """
    import cv2
    alto_img, ancho_img = imagen.shape[:2]
    escala = ancho_img / 1000
    alto = round(130 * escala)
    y0, margen = alto_img - alto, round(20 * escala)
    fuente, estado = cv2.FONT_HERSHEY_SIMPLEX, datos["estado"]

    # Fondo semitransparente: se mezcla solo la franja de abajo
    banda = imagen[y0:]
    fondo = banda.copy()
    fondo[:] = BOSQUE
    cv2.addWeighted(fondo, 0.75, banda, 0.25, 0, dst=banda)

    def texto(t, x, y, tam, color, grosor=2, derecha=False):
        t, g = _ascii(t), max(1, round(grosor * escala))
        if derecha:
            x -= cv2.getTextSize(t, fuente, tam * escala, g)[0][0]
        cv2.putText(imagen, t, (x, y), fuente, tam * escala, color, g, cv2.LINE_AA)

    if estado == "aviso":
        texto("VUELVE A ENFOCAR", margen, y0 + round(80 * escala), 1.5, ROJO, 3)
        return
    if estado == "esperando" or valor_mostrado is None:
        texto(datos["frase"].rstrip("."), margen, y0 + round(80 * escala), 1.0, SALVIA)
        return

    poker_ = datos["prob"] is not None
    texto("PROBABILIDAD DE GANAR" if poker_ else "RIESGO DE PASARSE SI PIDES",
          margen, y0 + round(35 * escala), 0.7, SALVIA)
    texto(f"{round(valor_mostrado * 100)}%", margen, y0 + round(105 * escala), 2.0, (255, 255, 255), 4)
    # Barra: fondo verde claro y relleno lila (póker) o petróleo (blackjack)
    x1, x2 = round(220 * escala), round(640 * escala)
    y1, y2 = y0 + round(60 * escala), y0 + round(100 * escala)
    cv2.rectangle(imagen, (x1, y1), (x2, y2), VERDE_CLARO, -1)
    cv2.rectangle(imagen, (x1, y1), (x1 + round((x2 - x1) * min(max(valor_mostrado, 0), 1)), y2),
                  LILA if poker_ else PETROLEO, -1)
    texto(datos["accion"].upper() if datos["accion"] else "PASADA", ancho_img - margen,
          y0 + round(90 * escala), 1.5, (255, 255, 255), 3, derecha=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fuente", required=True, help="vídeo, foto o número de webcam (0)")
    ap.add_argument("--juego", required=True, choices=["poker", "blackjack"])
    ap.add_argument("--pesos", default="/proyecto/models/runs/mejora5_aumento/weights/best.pt")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--rivales", type=int, default=1)
    ap.add_argument("--max-fotogramas", type=int, default=None)
    ap.add_argument("--simulaciones", type=int, default=2000)
    ap.add_argument("--votos", default="5/3",
                    help="N/K: una carta cuenta si sale en K de los últimos N fotogramas (1/1 = sin votación)")
    ap.add_argument("--guardar", default=None,
                    help="salida .webm anotado (se ve en navegador, Drive y YouTube), .mp4 (mp4v: "
                         "no se ve en navegadores), o .jpg/.png con solo el último fotograma")
    ap.add_argument("--sin-marcador", action="store_true",
                    help="con --guardar, no dibuja el marcador inferior (probabilidad/riesgo y acción)")
    args = ap.parse_args()
    try:
        votacion = cartas.Votacion(*map(int, args.votos.split("/")))
    except ValueError as e:
        ap.error(f"--votos debe ser N/K con 1 <= K <= N ({e})")
    fuente = int(args.fuente) if args.fuente.isdigit() else args.fuente
    escritor, ultima = None, None
    es_foto = bool(args.guardar) and args.guardar.lower().endswith((".jpg", ".jpeg", ".png"))
    if args.guardar:
        import cv2
        os.makedirs(os.path.dirname(os.path.abspath(args.guardar)), exist_ok=True)

    from ultralytics import YOLO  # aquí dentro para poder importar el módulo sin ultralytics
    flujo = YOLO(args.pesos).predict(source=fuente, stream=True, imgsz=args.imgsz,
                                     device="cpu", verbose=False)

    valor_mostrado = None  # valor que enseña la barra: se acerca al real poco a poco
    anterior, n, t_yolo, t_logica = None, 0, 0.0, 0.0
    flujo = iter(flujo)
    while args.max_fotogramas is None or n < args.max_fotogramas:
        t0 = time.perf_counter()
        resultado = next(flujo, None)  # la inferencia ocurre al pedir el siguiente fotograma
        t1 = time.perf_counter()
        if resultado is None:
            break
        n += 1
        # Semilla fija: mismas cartas -> misma salida, y así solo se imprime cuando algo cambia
        datos = analizar_datos(cartas.desde_yolo(resultado), args.juego, args.rivales,
                               args.simulaciones, semilla=0, votacion=votacion)
        lineas = datos["lineas"]
        objetivo = datos["prob"] if datos["prob"] is not None else datos["riesgo"]
        if objetivo is None:
            valor_mostrado = None  # sin valor: la barra se reinicia
        else:
            previo = 0.0 if valor_mostrado is None else valor_mostrado  # la primera vez sube desde 0
            valor_mostrado = previo + 0.25 * (objetivo - previo)
        t_yolo += t1 - t0
        t_logica += time.perf_counter() - t1
        if lineas != anterior:
            print(f"--- fotograma {n} ---")
            print("\n".join(lineas))
            anterior = lineas
        if args.guardar:
            # Las cajas son las de YOLO sin limpiar; el texto ya refleja las reglas R1-R4
            imagen = resultado.plot()
            dibujar_texto(imagen, lineas)
            if not args.sin_marcador:
                dibujar_marcador(imagen, datos, valor_mostrado)
            if not es_foto and escritor is None:
                fps = cv2.VideoCapture(fuente).get(cv2.CAP_PROP_FPS) if isinstance(fuente, str) else 0
                escritor = cv2.VideoWriter(args.guardar, cv2.VideoWriter_fourcc(*("VP80" if args.guardar.endswith(".webm") else "mp4v")),
                                           fps if fps and fps > 0 else 30,
                                           (imagen.shape[1], imagen.shape[0]))
            if escritor:
                escritor.write(imagen)
            ultima = imagen

    if escritor:
        escritor.release()
    if es_foto and ultima is not None:
        cv2.imwrite(args.guardar, ultima)
    if args.guardar:
        print(f"\nGuardado en {args.guardar}")

    total = t_yolo + t_logica
    if n:
        print(f"\n{n} fotogramas | YOLO {1000 * t_yolo / n:.0f} ms/fot | lógica "
              f"{1000 * t_logica / n:.0f} ms/fot | {n / total:.2f} FPS medios")


if __name__ == "__main__":
    main()
