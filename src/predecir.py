"""Recorrido de punta a punta: vídeo/foto/webcam -> YOLO -> reglas de la baraja -> juego.

Uso (dentro del contenedor):
    python src/predecir.py --fuente video.mp4 --juego poker
"""
import argparse
import time
from functools import lru_cache

import blackjack
import cartas
import poker

# shortcut: decide fotograma a fotograma; votación entre fotogramas (idea 2) pendiente si la salida parpadea


def _nombres(lista):
    """Clases separadas por espacios, o "-" si no hay ninguna."""
    return " ".join(c["clase"] for c in lista) or "-"


@lru_cache(maxsize=256)
def _probabilidad(mano, mesa, rivales, simulaciones, semilla):
    """Monte Carlo en caché: en vídeo las mismas cartas se repiten muchos fotogramas seguidos."""
    return poker.probabilidad_ganar(list(mano), list(mesa), rivales, simulaciones, semilla)


def analizar(detecciones, juego, rivales=1, simulaciones=2000, semilla=None):
    """Convierte las detecciones de UN fotograma en líneas de texto (función pura, sin YOLO)."""
    lista, avisos = cartas.limpiar(detecciones)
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


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fuente", required=True, help="vídeo, foto o número de webcam (0)")
    ap.add_argument("--juego", required=True, choices=["poker", "blackjack"])
    ap.add_argument("--pesos", default="/proyecto/models/runs/baseline/weights/best.pt")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--rivales", type=int, default=1)
    ap.add_argument("--max-fotogramas", type=int, default=None)
    ap.add_argument("--simulaciones", type=int, default=2000)
    args = ap.parse_args()
    fuente = int(args.fuente) if args.fuente.isdigit() else args.fuente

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
                          args.simulaciones, semilla=0)
        t_yolo += t1 - t0
        t_logica += time.perf_counter() - t1
        if lineas != anterior:
            print(f"--- fotograma {n} ---")
            print("\n".join(lineas))
            anterior = lineas

    total = t_yolo + t_logica
    if n:
        print(f"\n{n} fotogramas | YOLO {1000 * t_yolo / n:.0f} ms/fot | lógica "
              f"{1000 * t_logica / n:.0f} ms/fot | {n / total:.2f} FPS medios")


if __name__ == "__main__":
    main()
