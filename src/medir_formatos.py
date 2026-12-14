"""Compara velocidad (ms/imagen y FPS) y tamaño de los pesos en PyTorch, ONNX y OpenVINO (CPU).

Los archivos exportados quedan junto a los pesos (models/runs/..., ignorado por git).
Uso (dentro del contenedor):
    python src/medir_formatos.py --formatos pytorch,onnx,openvino --repeticiones 3 [--val data.yaml] [--nota "CPU ocupada"]
"""
import argparse
import csv
import statistics
import time
from pathlib import Path


def ruta_formato(pesos, formato):
    """Dónde deja Ultralytics el modelo exportado (junto a los .pt)."""
    p = Path(pesos)
    return {"pytorch": p, "onnx": p.with_suffix(".onnx"),
            "openvino": p.with_name(p.stem + "_openvino_model")}[formato]


def tamano_mb(ruta):
    """Tamaño en MB de un archivo o de una carpeta (OpenVINO exporta una carpeta)."""
    ruta = Path(ruta)
    archivos = [f for f in ruta.rglob("*") if f.is_file()] if ruta.is_dir() else [ruta]
    return sum(f.stat().st_size for f in archivos) / 1e6


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pesos", default="models/runs/baseline/weights/best.pt")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--formatos", default="pytorch,onnx,openvino")
    ap.add_argument("--imagenes", default="data/propias/val_propia/images", help="carpeta (solo *_orig*)")
    ap.add_argument("--max-imagenes", type=int, default=None)
    ap.add_argument("--repeticiones", type=int, default=3)
    ap.add_argument("--val", default=None, help="data.yaml: además calcula el mAP50-95 de cada formato")
    ap.add_argument("--tta", action="store_true", help="augment=True (TTA); solo tiene sentido con pytorch")
    ap.add_argument("--nota", default="", help='p. ej. "CPU ocupada por otro entrenamiento"')
    ap.add_argument("--salida", default="reports/entrenamiento/fps_formatos.csv")
    args = ap.parse_args()

    imagenes = sorted(p for p in Path(args.imagenes).glob("*_orig*")
                      if p.suffix.lower() in (".jpg", ".jpeg", ".png"))[:args.max_imagenes]
    if not imagenes:
        ap.error(f"No hay imágenes *_orig* en {args.imagenes}")

    from ultralytics import YOLO  # aquí dentro para poder importar el módulo sin ultralytics
    filas = []
    for fmt in args.formatos.split(","):
        ruta = ruta_formato(args.pesos, fmt)
        if not ruta.exists():  # exporta solo lo que falte (imgsz fijo, sin half/int8/dynamic)
            YOLO(args.pesos).export(format=fmt, imgsz=args.imgsz, half=False, int8=False, dynamic=False)
        modelo = YOLO(str(ruta), task="detect")
        pred = lambda im: modelo.predict(str(im), imgsz=args.imgsz, device="cpu", verbose=False,
                                      augment=args.tta)
        for im in imagenes[:2]:  # calentamiento
            pred(im)
        ms = []
        for _ in range(args.repeticiones):
            for im in imagenes:
                t = time.perf_counter()
                pred(im)
                ms.append((time.perf_counter() - t) * 1000)
        med = statistics.median(ms)
        fila = {"formato": fmt, "ms_mediana": round(med, 1), "fps": round(1000 / med, 2),
                "tamano_MB": round(tamano_mb(ruta), 1), "n_medidas": len(ms), "nota": args.nota}
        if args.val:  # comprueba que el formato no cambia los resultados
            fila["map50_95"] = round(float(modelo.val(data=args.val, imgsz=args.imgsz, device="cpu",
                                                      verbose=False).box.map), 4)
        filas.append(fila)
        print(fila)

    Path(args.salida).parent.mkdir(parents=True, exist_ok=True)
    with open(args.salida, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    print(f"Guardado: {args.salida}")


if __name__ == "__main__":
    main()
