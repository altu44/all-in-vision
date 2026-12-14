"""Dibuja la curva "callar o equivocarse" a partir de uno o varios *_barrido.csv (caso_de_uso.py --barrido).

Uso:
    python src/graficar_barrido.py --csv a_barrido.csv --nombre baseline [--csv b_barrido.csv --nombre otro]
Salida: reports/figures/curva_callar_equivocarse.png
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

VERDE, FONDO, GRID = "#204232", "#D4DED6", "#D0E3D0"
# (columna, etiqueta, color, grosor)
METRICAS = [("pct_errores_silenciosos", "Errores silenciosos", "#B5524A", 2),
            ("pct_abstenciones", 'Abstenciones ("vuelve a enfocar")', "#88B0A7", 2),
            ("pct_correctas", "Fotos correctas", VERDE, 3.5)]
ESTILOS = ["-", "--", ":"]
UMBRAL_ACTUAL = 0.25


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", action="append", required=True)
    ap.add_argument("--nombre", action="append", default=[])
    ap.add_argument("--salida", default="reports/figures/curva_callar_equivocarse.png")
    args = ap.parse_args()
    nombres = args.nombre + [Path(c).stem for c in args.csv[len(args.nombre):]]

    # Montserrat si está instalada; si no, DejaVu Sans (sin fallar)
    if any(f.name == "Montserrat" for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = "Montserrat"

    fig, ax = plt.subplots(figsize=(9, 5.5), facecolor=FONDO)
    ax.set_facecolor("#FFFFFF")
    for i, (ruta, nombre) in enumerate(zip(args.csv, nombres)):
        with open(ruta, encoding="utf-8") as f:
            filas = list(csv.DictReader(f))
        x = [float(r["umbral"]) for r in filas]
        for col, etiqueta, color, grosor in METRICAS:
            if col == "pct_correctas":
                y = [100 * int(r["correctas_con"]) / int(r["fotos"]) for r in filas]
            else:
                y = [float(r[col]) for r in filas]
            ax.plot(x, y, color=color, lw=grosor, ls=ESTILOS[i % 3],
                    label=etiqueta if len(args.csv) == 1 else f"{etiqueta} ({nombre})")

    ax.axvline(UMBRAL_ACTUAL, color=VERDE, lw=0.8)
    ax.text(UMBRAL_ACTUAL + 0.01, 50, "umbral actual 0,25", color=VERDE, rotation=90,
            va="center", fontsize=9)
    ax.set_title("Callar o equivocarse: efecto del umbral de confianza (val propia, 23 fotos originales)",
                 color=VERDE, fontsize=11, pad=12)
    ax.set_xlabel("Umbral de confianza", color=VERDE)
    ax.set_ylabel("% de fotos", color=VERDE)
    ax.set_ylim(-2, 102)
    ax.grid(color=GRID, lw=0.6)
    ax.tick_params(colors=VERDE)
    for s in ax.spines.values():
        s.set_color(VERDE)
    # Con varios modelos la leyenda va debajo, en columnas por modelo, para no tapar las curvas
    if len(args.csv) > 1:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=len(args.csv), fontsize=8,
                  facecolor="#FFFFFF", edgecolor=GRID, labelcolor=VERDE)
    else:
        ax.legend(loc="center right", fontsize=8, facecolor="#FFFFFF", edgecolor=GRID, labelcolor=VERDE)
    fig.tight_layout()
    Path(args.salida).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.salida, dpi=200, facecolor=FONDO)
    print(f"Guardado: {args.salida}")


if __name__ == "__main__":
    main()
