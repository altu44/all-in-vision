"""Corrige las detecciones de YOLO con las reglas de una baraja francesa de 52 cartas.

Una detección es un dict: {"clase": "AH", "conf": 0.91, "caja": (x1, y1, x2, y2)}
con la caja normalizada (valores entre 0 y 1).

Nota de diseño: NO se emparejan las dos esquinas de una misma carta, porque en un
abanico de cartas solapadas no hay forma fiable de saber qué esquinas son de la misma
carta sin ver su contorno. Por eso agrupamos por clase (cada clase es una carta única).
Excepción muy restringida (R5): si en la misma foto hay pares de esquinas confirmados (clases
con 2 cajas), su distancia típica sirve de regla; una esquina clara y otra dudosa, de clases
distintas y a esa distancia, se toman por la misma carta (la dudosa era una lectura errónea).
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


def _centro_y_alto(caja):
    return ((caja[0] + caja[2]) / 2, (caja[1] + caja[3]) / 2), caja[3] - caja[1]


def _dist_norm(a, b):
    """Distancia entre los centros de dos cajas / altura media de ambas (no depende de la escala)."""
    (xa, ya), ha = _centro_y_alto(a)
    (xb, yb), hb = _centro_y_alto(b)
    return ((xa - xb) ** 2 + (ya - yb) ** 2) ** 0.5 / ((ha + hb) / 2)


def _fusionar_esquinas(cartas, grupos, conf_clara, conf_dudosa, tol):
    """R5: fusiona esquinas contradictorias de una misma carta. Modifica `cartas` y la devuelve."""
    pares = sorted(_dist_norm(*g_cajas) for g_cajas in
                   ([c["caja"] for c in g] for g in grupos.values() if len(g) == 2))
    if not pares:
        return cartas  # sin pares confirmados no hay distancia de referencia
    ref = pares[len(pares) // 2] if len(pares) % 2 else (pares[len(pares) // 2 - 1] + pares[len(pares) // 2]) / 2
    solas = [c for c in cartas if c["esquinas"] == 1]
    fuertes = [c for c in solas if c["conf"] >= conf_clara]
    debiles = [c for c in solas if c["conf"] < conf_dudosa]
    opciones = []
    for f in fuertes:
        for d in debiles:
            dif = abs(_dist_norm(grupos[f["clase"]][0]["caja"], grupos[d["clase"]][0]["caja"]) - ref)
            if dif <= tol * ref:
                opciones.append((dif, f, d))
    usadas = set()
    for dif, f, d in sorted(opciones, key=lambda o: o[0]):  # voraz: la más cercana a la referencia
        if id(f) in usadas or id(d) in usadas:
            continue
        usadas |= {id(f), id(d)}
        f["esquinas"] = 2
        f["centro"] = ((f["centro"][0] + d["centro"][0]) / 2, (f["centro"][1] + d["centro"][1]) / 2)
        f["corregida"] = d["clase"]
        cartas.remove(d)
    return cartas


def limpiar(detecciones, conf_min=0.25, iou=0.5, conf_69=0.6, esquinas=False,
            conf_clara=0.70, conf_dudosa=0.50, tol=0.25):
    """Aplica las reglas R1-R5 (R5 solo con esquinas=True: desactivada por defecto, en val propia quitó una carta real). Devuelve (cartas, avisos)."""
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

    # R5: esquina contradictoria (la info queda en cartas[i]["corregida"], sin aviso)
    if esquinas:
        cartas = _fusionar_esquinas(cartas, grupos, conf_clara, conf_dudosa, tol)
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


# Hueco máximo (fracción del ancho de la imagen) entre centros consecutivos de una misma mano.
# Las cartas de una mano van solapadas o pegadas (centros a ~0,05-0,15 del ancho); dos montones
# separados por el jugador dejan un hueco claramente mayor. 0,25 deja margen a una mano abierta en abanico.
HUECO_MANOS = 0.25


def agrupar_manos(cartas, hueco=HUECO_MANOS):
    """Agrupa las cartas del jugador en manos por posición horizontal (lista de listas, de izquierda a derecha).

    Ordena por x del centro y abre una mano nueva cuando el hueco con la carta anterior supera `hueco`.
    shortcut: si algún grupo se queda con 1 sola carta (p. ej. YOLO no vio la pareja de un montón)
    no se separa nada y todo es una mano; mejor eso que inventar una mano de 1 carta. Afinar si hace falta.
    """
    orden = sorted(cartas, key=lambda c: c["centro"][0])
    manos = []
    for c in orden:
        if manos and c["centro"][0] - manos[-1][-1]["centro"][0] <= hueco:
            manos[-1].append(c)
        else:
            manos.append([c])
    if len(manos) > 1 and any(len(m) < 2 for m in manos):
        return [orden]
    return manos if manos else []


def quitar_ya_vistas(cartas, vistas):
    """Con una sola baraja una clase ya vista no puede salir otra vez: se quita y se avisa."""
    nuevas, avisos = [], []
    for c in cartas:
        if c["clase"] in vistas:
            avisos.append(f"{c['clase']} ya se había visto: no puede repetirse con una baraja")
        else:
            nuevas.append(c)
    return nuevas, avisos
