"""Medida del caso de uso (docs/definiciones.md, apartado 6): % de fotos totalmente correctas.

Definiciones:
- Etiquetas: formato YOLO, `labels/<foto>.txt` con `clase xc yc w h` normalizados; imágenes en
  `images/`. Las cartas reales de una foto son el conjunto de CLASES de sus etiquetas.
- SIN reglas: cartas predichas = clases de las cajas de YOLO con conf >= conf_min (0,25 como
  predict). Foto correcta si conjunto predicho == conjunto real.
- CON reglas (lo que haría la app): `cartas.limpiar(desde_yolo(r))`.
    * Si hay avisos la app no da resultado ("vuelve a enfocar"): ABSTENCIÓN.
    * Sin avisos: CORRECTA si las clases == reales; si no, ERROR SILENCIOSO (la app se
      equivoca sin avisar: lo peor). Sin reglas no hay abstenciones: todo fallo es silencioso.
- Confusiones 6<->9: cajas predichas (crudas, conf >= conf_min) de rango 6 con IoU >= 0,5 sobre
  una caja real de rango 9, y viceversa (sea o no del mismo palo).
- "Clase equivocada en la misma esquina": caja predicha con IoU >= 0,5 sobre una caja real de
  otra clase (incluye las confusiones 6<->9).

La lógica (`evaluar_foto`) no necesita ultralytics; YOLO solo se importa en `main`.

Uso (dentro del contenedor):
    python src/caso_de_uso.py --pesos /proyecto/models/runs/baseline/weights/best.pt \\
        --carpeta /proyecto/data/propias/val_propia --patron "*_orig*" --salida reports/x.csv
Escribe <salida> (una fila por foto) y <salida sin .csv>_resumen.csv (tabla final).
"""
import argparse
import csv
import os
from pathlib import Path

import cartas

IOU_ESQUINA = 0.5  # una caja predicha "es la misma esquina" que una real si IoU >= 0,5


def leer_etiquetas(ruta, nombres):
    """Lee un .txt YOLO y devuelve [{"clase", "caja" (x1,y1,x2,y2)}]; `nombres` traduce id -> clase."""
    reales = []
    for linea in Path(ruta).read_text().splitlines():
        if not linea.strip():
            continue
        c, xc, yc, w, h = linea.split()[:5]
        xc, yc, w, h = map(float, (xc, yc, w, h))
        reales.append({"clase": nombres[int(c)],
                       "caja": (xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2)})
    return reales


def _rango(clase):
    return cartas.rango_y_palo(clase)[0]


def evaluar_foto(reales, detecciones, conf_min=0.25, esquinas=False):
    """Compara las etiquetas reales con las detecciones de UNA foto (lógica pura, sin YOLO).

    `reales` y `detecciones` son listas de dicts con "clase" y "caja" (las detecciones, además "conf").
    """
    cajas = [d for d in detecciones if d["conf"] >= conf_min]
    reales_set = {r["clase"] for r in reales}
    sin_reglas = {d["clase"] for d in cajas}

    # Con reglas: avisos -> la app no responde (abstención)
    lista, avisos = cartas.limpiar(detecciones, conf_min=conf_min, esquinas=esquinas)
    con_reglas = {c["clase"] for c in lista}
    if avisos:
        resultado = "abstencion"
    else:
        resultado = "correcta" if con_reglas == reales_set else "error_silencioso"

    # Confusiones: cada caja predicha frente a las reales que solapa (IoU >= 0,5) de otra clase
    n_69 = n_otra = 0
    for d in cajas:
        for r in reales:
            if r["clase"] != d["clase"] and cartas._iou(d["caja"], r["caja"]) >= IOU_ESQUINA:
                n_otra += 1
                if {_rango(d["clase"]), _rango(r["clase"])} == {"6", "9"}:
                    n_69 += 1
                break  # una caja predicha cuenta una sola vez
    return {
        "cartas_reales": sorted(reales_set),
        "predichas_sin_reglas": sorted(sin_reglas),
        "correcta_sin_reglas": sin_reglas == reales_set,
        "predichas_con_reglas": sorted(con_reglas),
        "avisos": avisos,
        "resultado_con_reglas": resultado,
        "confusiones_69": n_69,
        "clase_equivocada_misma_esquina": n_otra,
    }


def resumir(filas):
    """Resumen sobre la lista de dicts de `evaluar_foto`: porcentajes y conteos de cajas."""
    n = len(filas)
    ok_sin = sum(f["correcta_sin_reglas"] for f in filas)
    con = [f["resultado_con_reglas"] for f in filas]
    return {
        "fotos": n,
        "correctas_sin": ok_sin, "errores_sin": n - ok_sin,
        "correctas_con": con.count("correcta"), "abstenciones_con": con.count("abstencion"),
        "errores_con": con.count("error_silencioso"),
        "confusiones_69": sum(f["confusiones_69"] for f in filas),
        "clase_equivocada": sum(f["clase_equivocada_misma_esquina"] for f in filas),
    }


def tabla(r):
    """Filas [métrica, sin reglas, con reglas] del resumen (la misma tabla que se imprime y se guarda)."""
    n = r["fotos"] or 1
    p = lambda x: f"{100 * x / n:.1f} % ({x}/{r['fotos']})"
    return [
        ["Métrica", "Sin reglas", "Con reglas"],
        ["Fotos totalmente correctas", p(r["correctas_sin"]), p(r["correctas_con"])],
        ['Abstenciones ("vuelve a enfocar")', "0 %", p(r["abstenciones_con"])],
        ["Errores silenciosos", p(r["errores_sin"]), p(r["errores_con"])],
        ["Confusiones 6<->9 (cajas)", r["confusiones_69"], ""],
        ["Clase equivocada en la misma esquina (cajas)", r["clase_equivocada"], ""],
    ]


def barrido(datos, umbrales, esquinas=False):
    """Curva "callar o equivocarse" (lógica pura). `datos` = lista de (reales, detecciones) por foto.

    Devuelve una fila (dict) por umbral con conteos y porcentajes (0-100) de la medida CON reglas.
    """
    filas = []
    for u in umbrales:
        r = resumir([evaluar_foto(re, de, conf_min=u, esquinas=esquinas) for re, de in datos])
        n = r["fotos"] or 1
        responde = r["correctas_con"] + r["errores_con"]
        filas.append({
            "umbral": round(u, 2), "fotos": r["fotos"],
            "correctas_con": r["correctas_con"], "abstenciones_con": r["abstenciones_con"],
            "errores_con": r["errores_con"], "correctas_sin": r["correctas_sin"],
            "errores_sin": r["errores_sin"],
            "pct_responde": round(100 * responde / n, 1),
            # vacío si no responde ninguna foto (no hay acierto que medir)
            "pct_acierto_si_responde": round(100 * r["correctas_con"] / responde, 1) if responde else "",
            "pct_errores_silenciosos": round(100 * r["errores_con"] / n, 1),
            "pct_abstenciones": round(100 * r["abstenciones_con"] / n, 1),
        })
    return filas


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pesos", required=True)
    ap.add_argument("--carpeta", required=True, help="carpeta con images/ y labels/")
    ap.add_argument("--patron", default="*", help='filtro de imágenes, p. ej. "*_orig*"')
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--salida", default="reports/entrenamiento/caso_uso.csv")
    ap.add_argument("--esquinas", action="store_true", help="activa la regla R5 (experimental, para comparar)")
    ap.add_argument("--tta", action="store_true", help="predice con augment=True (test-time augmentation)")
    ap.add_argument("--barrido", action="store_true",
                    help="predice con conf=0,05 y barre los umbrales 0,05..0,90 -> <salida>_barrido.csv")
    args = ap.parse_args()
    # con --barrido se predice una vez con el umbral mínimo; los demás se filtran en memoria
    conf_pred = 0.05 if args.barrido else args.conf

    imagenes = sorted(p for p in (Path(args.carpeta) / "images").glob(args.patron)
                      if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not imagenes:
        ap.error(f"No hay imágenes que cumplan {args.patron!r} en {args.carpeta}/images")

    from ultralytics import YOLO  # aquí dentro para poder importar el módulo sin ultralytics
    filas, datos = [], []
    for res in YOLO(args.pesos).predict([str(p) for p in imagenes], imgsz=args.imgsz, conf=conf_pred,
                                        device="cpu", stream=True, verbose=False,
                                        augment=args.tta):
        foto = Path(res.path).stem
        reales = leer_etiquetas(Path(args.carpeta) / "labels" / f"{foto}.txt", res.names)
        dets = cartas.desde_yolo(res)
        datos.append((reales, dets))
        fila = evaluar_foto(reales, dets, args.conf, esquinas=args.esquinas)
        fila["foto"] = foto
        filas.append(fila)

    # CSV por foto (las listas se escriben separadas por espacios)
    columnas = ["foto", "cartas_reales", "predichas_sin_reglas", "correcta_sin_reglas",
                "predichas_con_reglas", "avisos", "resultado_con_reglas", "confusiones_69",
                "clase_equivocada_misma_esquina"]
    os.makedirs(os.path.dirname(os.path.abspath(args.salida)), exist_ok=True)
    with open(args.salida, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(columnas)
        for fila in filas:
            w.writerow([" ".join(v) if k in ("cartas_reales", "predichas_sin_reglas", "predichas_con_reglas")
                        else " | ".join(v) if k == "avisos" else v
                        for k, v in ((c, fila[c]) for c in columnas)])

    # Resumen: se imprime y se guarda en <salida sin .csv>_resumen.csv
    filas_tabla = tabla(resumir(filas))
    ruta_res = str(Path(args.salida).with_suffix("")) + "_resumen.csv"
    with open(ruta_res, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(filas_tabla)
    print(f"\n{len(filas)} fotos | conf >= {args.conf} | imgsz {args.imgsz}")
    for t in filas_tabla:
        print("| " + " | ".join(str(x) for x in t) + " |")
    print(f"\nGuardado: {args.salida} y {ruta_res}")

    if args.barrido:
        filas_b = barrido(datos, [round(0.05 * i, 2) for i in range(1, 19)], args.esquinas)  # 0,05 ... 0,90
        ruta_b = str(Path(args.salida).with_suffix("")) + "_barrido.csv"
        with open(ruta_b, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(filas_b[0]))
            w.writeheader()
            w.writerows(filas_b)
        print(f"Barrido guardado: {ruta_b}")


if __name__ == "__main__":
    main()
