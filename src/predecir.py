"""Recorrido de punta a punta: vídeo/foto/webcam -> YOLO -> reglas de la baraja -> juego.

Uso (dentro del contenedor):
    python src/predecir.py --fuente video.mp4 --juego poker
"""
import argparse
import os
import time
import unicodedata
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


def analizar(detecciones, juego, rivales=1, simulaciones=2000, semilla=None, votacion=None):
    """Convierte las detecciones de UN fotograma en líneas de texto (sin YOLO).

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

    # Si hay avisos no nos fiamos de las cartas: no se calcula nada
    if avisos:
        return lineas + ["⚠ vuelve a enfocar"]

    if juego == "poker":
        if len(mano) != 2:
            return lineas + ["esperando 2 cartas del jugador"]
        if len(otras) not in poker.FASES:
            return lineas + [f"mesa con {len(otras)} cartas: no es una fase válida"]
        prob = _probabilidad(tuple(mano), tuple(otras), rivales, simulaciones, semilla)
        accion, motivo = poker.recomendar(prob, rivales)
        return lineas + [f"fase: {poker.fase(otras)}", f"recomendación: {accion} ({motivo})"]

    # blackjack
    if len(mano) < 2:
        return lineas + ["esperando al menos 2 cartas del jugador"]
    if len(otras) != 1:
        return lineas + [f"esperando 1 carta del crupier (hay {len(otras)})"]
    total, blanda = blackjack.valor(mano)
    crupier = blackjack.valor(otras)[0]  # As = 11, figuras = 10
    lineas.append(f"jugador suma {total}{' (blanda)' if blanda else ''}, crupier {crupier}")
    try:
        return lineas + [f"jugada: {blackjack.estrategia(mano, crupier)}"]
    except ValueError:
        return lineas + ["mano pasada de 21"]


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


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fuente", required=True, help="vídeo, foto o número de webcam (0)")
    ap.add_argument("--juego", required=True, choices=["poker", "blackjack"])
    ap.add_argument("--pesos", default="/proyecto/models/runs/baseline/weights/best.pt")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--rivales", type=int, default=1)
    ap.add_argument("--max-fotogramas", type=int, default=None)
    ap.add_argument("--simulaciones", type=int, default=2000)
    ap.add_argument("--votos", default="5/3",
                    help="N/K: una carta cuenta si sale en K de los últimos N fotogramas (1/1 = sin votación)")
    ap.add_argument("--guardar", default=None,
                    help="salida .mp4 anotado, o .jpg/.png con solo el último fotograma")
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
        lineas = analizar(cartas.desde_yolo(resultado), args.juego, args.rivales,
                          args.simulaciones, semilla=0, votacion=votacion)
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
            if not es_foto and escritor is None:
                fps = cv2.VideoCapture(fuente).get(cv2.CAP_PROP_FPS) if isinstance(fuente, str) else 0
                escritor = cv2.VideoWriter(args.guardar, cv2.VideoWriter_fourcc(*"mp4v"),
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
