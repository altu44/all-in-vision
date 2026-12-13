"""Prepara los datos de la mejora 2: fotos reales nuevas + dataset sintético.

Lee una exportación YOLO de Roboflow (nuestras fotos), descarta las sesiones
reservadas (s01-s04: val_propia y test), reasigna los ids de clase por nombre
al orden de configs/data.yaml, copia las fotos repetidas y escribe el YAML de
entrenamiento con rutas absolutas.
"""
import argparse
import re
import shutil
import sys
from collections import Counter
from pathlib import Path


EXTENSIONES = {".jpg", ".jpeg", ".png"}
SESIONES_RESERVADAS = {1, 2, 3, 4}   # val_propia (s04) y test (s01-s03): nunca se entrena con ellas
SEISES_NUEVES = ["6C", "6D", "6H", "6S", "9C", "9D", "9H", "9S"]
RAIZ = Path(__file__).resolve().parents[1]


def sesion_de(nombre):
    """Número de sesión según el nombre (s05_001_jpg.rf.xxx.jpg -> 5) o None."""
    m = re.match(r"^s(\d+)_", nombre)
    return int(m.group(1)) if m else None


def leer_nombres(ruta_yaml):
    """Devuelve {id: nombre} de `names` de un data.yaml (lista [..], lista con guiones o dict id: nombre).

    Sin PyYAML a propósito: así corre igual en el PC y en Colab sin instalar nada.
    """
    texto = Path(ruta_yaml).read_text(encoding="utf-8")
    # El bloque acaba en la siguiente clave (nc:, train:...); Roboflow escribe la lista sin sangría ("- 10C")
    m = re.search(r"^names:\s*(.*?)(?=^[A-Za-z_]\w*:|\Z)", texto, re.S | re.M)
    if not m:
        raise ValueError(f"{ruta_yaml}: no tiene `names`")
    bloque = m.group(1)
    limpiar = lambda x: x.strip().strip("'\"")
    if bloque.lstrip().startswith("["):
        return dict(enumerate(limpiar(x) for x in bloque.strip().strip("[]").split(",") if x.strip()))
    pares = re.findall(r"^\s*(\d+):\s*(\S+)", bloque, re.M)
    if pares:
        return {int(k): limpiar(v) for k, v in pares}
    return dict(enumerate(limpiar(x) for x in re.findall(r"^\s*-\s*(\S+)", bloque, re.M)))


def reasignar_etiqueta(ruta_txt, mapa):
    """Lee una etiqueta, valida cada línea y devuelve líneas con el id nuevo.

    mapa: {id del export: id de configs/data.yaml}. Etiqueta ausente = sin cartas.
    """
    if not ruta_txt.exists():
        return []
    salida = []
    for n, linea in enumerate(ruta_txt.read_text(encoding="utf-8").splitlines(), 1):
        if not linea.strip():
            continue
        partes = linea.split()
        try:
            if len(partes) != 5:
                raise ValueError("debe tener 5 columnas")
            cid = int(partes[0])
            coords = [float(x) for x in partes[1:]]
            if not all(0.0 <= c <= 1.0 for c in coords):
                raise ValueError("coordenadas fuera de [0,1]")
            if cid not in mapa:
                raise ValueError(f"id de clase {cid} no está en el data.yaml del export")
        except ValueError as e:
            raise ValueError(f"{ruta_txt} línea {n}: {e} -> '{linea}'")
        salida.append(" ".join([str(mapa[cid])] + partes[1:]))
    return salida


def preparar(export, cartas, clases, salida, repetir=5):
    export, cartas, salida = Path(export), Path(cartas), Path(salida)
    for carpeta in (export, cartas / "train" / "images", cartas / "valid" / "images"):
        if not carpeta.is_dir():
            raise FileNotFoundError(f"No existe la carpeta: {carpeta}")
    if not (export / "data.yaml").is_file():
        raise FileNotFoundError(f"Falta {export / 'data.yaml'}")
    if repetir < 1:
        raise ValueError("--repetir debe ser >= 1")

    nombres = leer_nombres(clases)                      # id -> nombre (orden definitivo)
    if not leer_nombres(export / "data.yaml"):
        raise ValueError(f"{export / 'data.yaml'}: no se ha podido leer ninguna clase en `names`")
    id_por_nombre = {v: k for k, v in nombres.items()}
    mapa = {}
    for i, nombre in leer_nombres(export / "data.yaml").items():
        if nombre not in id_por_nombre:
            raise ValueError(f"Clase desconocida en el export: '{nombre}'")
        mapa[i] = id_por_nombre[nombre]

    por_sesion, descartadas, cajas = Counter(), [], Counter()
    vacias = 0
    destino_img, destino_lab = salida / "reales" / "images", salida / "reales" / "labels"
    imagenes = sorted(p for s in ("train", "valid", "test")
                      if (export / s / "images").is_dir()
                      for p in (export / s / "images").iterdir()
                      if p.suffix.lower() in EXTENSIONES)

    copias = []   # (imagen, líneas de etiqueta) ya validadas, antes de escribir nada
    for img in imagenes:
        ses = sesion_de(img.name)
        if ses is None:
            descartadas.append((img.name, "sin sesión en el nombre"))
        elif ses in SESIONES_RESERVADAS:
            descartadas.append((img.name, f"sesión s{ses:02d} reservada"))
        else:
            lineas = reasignar_etiqueta(img.parent.parent / "labels" / (img.stem + ".txt"), mapa)
            por_sesion[ses] += 1
            vacias += not lineas
            cajas.update(nombres[int(l.split()[0])] for l in lineas)
            copias.append((img, lineas))
    if not copias:
        raise ValueError("No queda ninguna foto nueva (sesión s05 o posterior) tras filtrar")

    for carpeta in (destino_img, destino_lab):
        shutil.rmtree(carpeta, ignore_errors=True)     # que una ejecución nueva no mezcle restos
        carpeta.mkdir(parents=True)
    for img, lineas in copias:
        for r in range(repetir):
            # shortcut: repetir no añade información nueva, solo pesa más; con más fotos, bajar --repetir.
            nuevo = f"{img.stem}_r{r}"
            shutil.copy2(img, destino_img / (nuevo + img.suffix))
            (destino_lab / (nuevo + ".txt")).write_text("\n".join(lineas) + ("\n" if lineas else ""), encoding="utf-8")

    # Rutas absolutas con / (as_posix) para que sirvan igual en Windows y en Linux
    sintetico = (cartas / "train" / "images").resolve().as_posix()
    ruta_yaml = salida / "data_mejora2.yaml"
    ruta_yaml.write_text(
        f"train:\n  - {sintetico}\n  - {destino_img.resolve().as_posix()}\n"
        f"val: {(cartas / 'valid' / 'images').resolve().as_posix()}\n"
        f"nc: {len(nombres)}\nnames:\n"
        + "".join(f"  {k}: {nombres[k]}\n" for k in sorted(nombres)), encoding="utf-8")

    cajas_clase = {nombres[k]: cajas.get(nombres[k], 0) for k in sorted(nombres)}
    return {
        "fotos_por_sesion": dict(sorted(por_sesion.items())),
        "fotos_sin_cartas": vacias,
        "descartadas": descartadas,
        "cajas_por_clase": cajas_clase,
        "clases_sin_cajas": [c for c, n in cajas_clase.items() if n == 0],
        "cajas_6_y_9": {c: cajas_clase[c] for c in SEISES_NUEVES},
        "yaml": ruta_yaml,
    }


def imprimir(r):
    print("Fotos nuevas por sesión:", {f"s{k:02d}": v for k, v in r["fotos_por_sesion"].items()})
    print("Fotos sin cartas:", r["fotos_sin_cartas"])
    print(f"Descartadas: {len(r['descartadas'])}")
    for nombre, motivo in r["descartadas"]:
        print(f"  - {nombre}: {motivo}")
    print("Cajas por clase:", ", ".join(f"{c}={n}" for c, n in r["cajas_por_clase"].items()))
    print("Clases con 0 cajas:", r["clases_sin_cajas"] or "ninguna")
    print("Cajas de 6 y 9:", r["cajas_6_y_9"])
    print("YAML:", r["yaml"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--export", required=True, help="exportación YOLO de Roboflow (data.yaml + splits)")
    p.add_argument("--cartas", required=True, help="dataset sintético (train/images y valid/images)")
    p.add_argument("--clases", default=str(RAIZ / "configs" / "data.yaml"))
    p.add_argument("--salida", required=True)
    p.add_argument("--repetir", type=int, default=5)
    a = p.parse_args()
    try:
        imprimir(preparar(a.export, a.cartas, a.clases, a.salida, a.repetir))
    except (ValueError, FileNotFoundError) as e:
        sys.exit(f"ERROR: {e}")


if __name__ == "__main__":
    main()
