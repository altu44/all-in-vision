"""Corrige las detecciones de YOLO con las reglas de una baraja francesa de 52 cartas.

Una detección es un dict: {"clase": "AH", "conf": 0.91, "caja": (x1, y1, x2, y2)}
con la caja normalizada (valores entre 0 y 1).

Nota de diseño: NO se emparejan las dos esquinas de una misma carta, porque en un
abanico de cartas solapadas no hay forma fiable de saber qué esquinas son de la misma
carta sin ver su contorno. Por eso agrupamos por clase (cada clase es una carta única).
"""

from collections import deque

RANGOS = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"]
PALOS = ["C", "D", "H", "S"]


def rango_y_palo(clase):
    """Separa "10H" en ("10", "H"). Lanza ValueError si la clase no existe."""
    rango, palo = str(clase)[:-1], str(clase)[-1:]
    if rango not in RANGOS or palo not in PALOS:
        raise ValueError(f"Clase de carta no válida: {clase!r}")
    return rango, palo


def desde_yolo(resultado):
    """Convierte un Results de ultralytics en una lista de detecciones (sin importar ultralytics)."""
    cajas = resultado.boxes
    return [
        {"clase": resultado.names[int(c)], "conf": float(p), "caja": tuple(b)}
        for b, p, c in zip(cajas.xyxyn.tolist(), cajas.conf.tolist(), cajas.cls.tolist())
    ]


def _iou(a, b):
    """Intersección sobre unión de dos cajas (x1, y1, x2, y2)."""
    ancho = min(a[2], b[2]) - max(a[0], b[0])
    alto = min(a[3], b[3]) - max(a[1], b[1])
    if ancho <= 0 or alto <= 0:
        return 0.0
    inter = ancho * alto
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union


def limpiar(detecciones, conf_min=0.25, iou=0.5, conf_69=0.6):
    """Aplica las reglas R1-R4. Devuelve (cartas, avisos)."""
    avisos = []
    # Descarta lo poco seguro y ordena de mayor a menor confianza
    dets = sorted((d for d in detecciones if d["conf"] >= conf_min),
                  key=lambda d: d["conf"], reverse=True)

    # R1: la NMS de YOLO es por clase y deja pasar "AH y AD en la misma esquina".
    # Recorriendo de mayor a menor conf, se descarta la caja que se solape con otra
    # ya aceptada de clase distinta.
    aceptadas = []
    for d in dets:
        rival = next((a for a in aceptadas
                      if a["clase"] != d["clase"] and _iou(a["caja"], d["caja"]) > iou), None)
        if rival:
            avisos.append(f"{d['clase']} ({d['conf']:.2f}) descartada: se solapa con "
                          f"{rival['clase']} ({rival['conf']:.2f})")
        else:
            aceptadas.append(d)

    # R2: una carta por clase (con una sola baraja no hay clases repetidas)
    grupos = {}
    for d in aceptadas:
        grupos.setdefault(d["clase"], []).append(d)

    cartas = []
    for clase, cajas in grupos.items():
        centros = [((c["caja"][0] + c["caja"][2]) / 2, (c["caja"][1] + c["caja"][3]) / 2)
                   for c in cajas]
        cartas.append({
            "clase": clase,
            "conf": max(c["conf"] for c in cajas),
            "esquinas": len(cajas),
            "centro": (sum(x for x, _ in centros) / len(centros),
                       sum(y for _, y in centros) / len(centros)),
        })
        # R3: una carta enseña como mucho 2 esquinas
        if len(cajas) > 2:
            avisos.append(f"más esquinas de {clase} de las posibles ({len(cajas)}): probable confusión")

    cartas.sort(key=lambda c: c["conf"], reverse=True)

    # R4: confundir 6 y 9 es el error de mayor impacto; con poca confianza se avisa (la carta se mantiene)
    for c in cartas:
        if rango_y_palo(c["clase"])[0] in ("6", "9") and c["conf"] < conf_69:
            avisos.append(f"6/9 dudoso: {c['clase']} (conf {c['conf']:.2f}), vuelve a enfocar")
    return cartas, avisos


class Votacion:
    """Estabiliza la salida en vídeo: una carta (o un aviso) solo cuenta si sale en k de los últimos n fotogramas."""

    def __init__(self, n=5, k=3):
        if not 1 <= k <= n:
            raise ValueError(f"Se necesita 1 <= k <= n (k={k}, n={n})")
        self.k = k
        self.historial = deque(maxlen=n)  # (cartas, avisos) de cada fotograma reciente

    def actualizar(self, cartas, avisos):
        """Guarda el fotograma y devuelve (cartas_estables, avisos_estables)."""
        self.historial.append((cartas, avisos))

        # Cuántos fotogramas tienen cada clase; el dict que queda es el más reciente (centro actual)
        veces, recientes = {}, {}
        for cartas_f, _ in self.historial:
            for c in cartas_f:
                veces[c["clase"]] = veces.get(c["clase"], 0) + 1
                recientes[c["clase"]] = c
        estables = [c for clase, c in recientes.items() if veces[clase] >= self.k]
        estables.sort(key=lambda c: c["conf"], reverse=True)

        # Avisos: si hubo alguno en k fotogramas, se devuelven los del fotograma más reciente que los tenga
        con_aviso = [a for _, a in self.historial if a]
        return estables, (con_aviso[-1] if len(con_aviso) >= self.k else [])


def separar_por_zona(cartas, corte_y=0.5):
    """Divide en (abajo, arriba): abajo = jugador (y >= corte_y), arriba = mesa/crupier."""
    abajo = [c for c in cartas if c["centro"][1] >= corte_y]
    arriba = [c for c in cartas if c["centro"][1] < corte_y]
    return abajo, arriba


def quitar_ya_vistas(cartas, vistas):
    """Con una sola baraja una clase ya vista no puede salir otra vez: se quita y se avisa."""
    nuevas, avisos = [], []
    for c in cartas:
        if c["clase"] in vistas:
            avisos.append(f"{c['clase']} ya se había visto: no puede repetirse con una baraja")
        else:
            nuevas.append(c)
    return nuevas, avisos
