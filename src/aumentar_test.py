"""Genera variantes transformadas (con etiquetas YOLO) de fotos propias anotadas
para formar un conjunto de test de robustez.

Uso (Docker):
  docker compose run --rm jupyter python /proyecto/src/aumentar_test.py --entrada data/propias/roboflow
Reparto usado (cada sesión entera en un solo conjunto, sin fugas):
  test:        --sesiones s01,s02,s03 --min 14 --max 19
  val propia:  --sesiones s04 --salida data/propias/val_propia
  val pública aumentada: --entrada data/cartas/valid --yaml-entrada data/cartas/data.yaml
                         --salida data/cartas/valid_aumentado --min 1 --max 1
Autocomprobación:
  ... python /proyecto/src/aumentar_test.py --autocomprobar
Sin rotación ni perspectiva (mejora 5): añadir --sin-giros

Decisiones:
- Nunca se voltea en espejo: las cartas reflejadas no existen.
- El borde que deja una transformación geométrica se rellena con gris constante
  (no con reflejo: el reflejo crearía cartas "fantasma" sin etiqueta).
"""
import argparse
import csv
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

EXT_IMG = {".jpg", ".jpeg", ".png", ".bmp"}
SPLITS = ["", "train", "valid", "val", "test"]  # "" = images/ y labels/ en la raíz
GEOMETRICAS = ["rotación", "escala", "perspectiva", "traslación"]
FOTOMETRICAS = ["brillo_contraste", "gamma", "tono_saturación", "desenfoque",
                "ruido", "sombra", "jpeg"]
GRIS = (114, 114, 114)


# ---------------------------------------------------------------- clases
def leer_nombres(ruta_yaml):
    """Devuelve la lista de nombres de clase de un data.yaml (lista o dict)."""
    names = yaml.safe_load(Path(ruta_yaml).read_text(encoding="utf-8"))["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    return [str(n) for n in names]


def construir_remapeo(names_exp, names_ref, conteo):
    """Mapa id_exportación -> id_referencia, por NOMBRE (el orden puede diferir).
    Si hay clases que no existen en la referencia, falla listándolas con su nº de cajas."""
    desconocidas = [(i, n) for i, n in enumerate(names_exp) if n not in names_ref]
    if desconocidas:
        lista = "\n".join(f"  - '{n}' (id {i}): {conteo.get(i, 0)} cajas" for i, n in desconocidas)
        raise ValueError("Clases de la exportación que no existen en la referencia:\n" + lista)
    return {i: names_ref.index(n) for i, n in enumerate(names_exp)}


# ------------------------------------------------------------- etiquetas
def leer_etiquetas(ruta, w, h):
    """Lee un .txt YOLO y devuelve lista de (cls, x1, y1, x2, y2) en píxeles."""
    cajas = []
    for linea in ruta.read_text(encoding="utf-8").splitlines():
        p = linea.split()
        if not p:
            continue
        cls, v = int(float(p[0])), [float(x) for x in p[1:]]
        if len(v) > 4:  # polígono: x1 y1 x2 y2 ... -> caja envolvente
            print(f"AVISO: polígono en {ruta.name}, se convierte a caja envolvente")
            xs, ys = np.array(v[0::2]) * w, np.array(v[1::2]) * h
            cajas.append((cls, xs.min(), ys.min(), xs.max(), ys.max()))
        else:
            cx, cy, bw, bh = v
            cajas.append((cls, (cx - bw / 2) * w, (cy - bh / 2) * h,
                          (cx + bw / 2) * w, (cy + bh / 2) * h))
    return cajas


def escribir_etiquetas(ruta, cajas, w, h):
    """Escribe cajas (cls, x1, y1, x2, y2 en píxeles) como líneas YOLO normalizadas."""
    lineas = []
    for cls, x1, y1, x2, y2 in cajas:
        v = [(x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h]
        lineas.append(f"{cls} " + " ".join(f"{min(max(x, 0), 1):.6f}" for x in v))
    ruta.write_text("\n".join(lineas) + "\n", encoding="utf-8")


# ------------------------------------------------------------- tamaño
def reducir(img, lado_max):
    """Reduce la imagen (misma proporción, INTER_AREA) si su lado mayor supera lado_max.
    lado_max=0 -> no reduce. Las etiquetas están normalizadas, así que no cambian."""
    h, w = img.shape[:2]
    if lado_max <= 0 or max(h, w) <= lado_max:
        return img
    f = lado_max / max(h, w)
    return cv2.resize(img, (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_AREA)


# ------------------------------------------------------------- geometría
def matriz_geometrica(w, h, angulo=0.0, escala=1.0, desp_esq=None, tx=0.0, ty=0.0):
    """Una única matriz 3x3: rotación+escala (centro de la imagen), luego perspectiva
    (desplazamiento de esquinas en fracción del tamaño) y luego traslación (fracción)."""
    A = np.vstack([cv2.getRotationMatrix2D((w / 2, h / 2), angulo, escala), [0, 0, 1]])
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = src + (np.zeros((4, 2)) if desp_esq is None else np.asarray(desp_esq)) * [w, h]
    P = cv2.getPerspectiveTransform(src, np.float32(dst))
    T = np.array([[1, 0, tx * w], [0, 1, ty * h], [0, 0, 1]], dtype=np.float64)
    return T @ P @ A


def transformar_cajas(M, cajas, w, h):
    """Transforma las 4 esquinas de cada caja con M y toma el rectángulo envolvente.
    Descarta cajas con <40 % de su área visible o con algún lado <4 px."""
    salida = []
    for cls, x1, y1, x2, y2 in cajas:
        esq = np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]).reshape(-1, 1, 2)
        t = cv2.perspectiveTransform(esq, M).reshape(-1, 2)
        a, b = t.min(axis=0), t.max(axis=0)
        area_total = (b[0] - a[0]) * (b[1] - a[1])
        a2, b2 = np.maximum(a, 0), np.minimum(b, [w, h])  # recorte a la imagen
        lx, ly = b2[0] - a2[0], b2[1] - a2[1]
        if lx < 4 or ly < 4 or lx * ly < 0.4 * area_total:
            continue
        salida.append((cls, float(a2[0]), float(a2[1]), float(b2[0]), float(b2[1])))
    return salida


def geometria_aleatoria(rng, elegidas, w, h):
    """Elige parámetros de las geométricas elegidas; devuelve (matriz, texto)."""
    p, txt = {}, []
    if "rotación" in elegidas:
        p["angulo"] = rng.uniform(-15, 15); txt.append(f"rot={p['angulo']:.1f}°")
    if "escala" in elegidas:
        p["escala"] = rng.uniform(0.85, 1.15); txt.append(f"escala={p['escala']:.2f}")
    if "perspectiva" in elegidas:
        p["desp_esq"] = rng.uniform(-0.06, 0.06, (4, 2))
        txt.append("persp=" + ",".join(f"{x:.3f}" for x in p["desp_esq"].ravel()))
    if "traslación" in elegidas:
        p["tx"], p["ty"] = rng.uniform(-0.08, 0.08, 2)
        txt.append(f"tras=({p['tx']:.3f},{p['ty']:.3f})")
    return matriz_geometrica(w, h, **p), txt


# ------------------------------------------------------------ fotométricas
def aplicar_fotometrica(nombre, img, rng):
    """Aplica una transformación fotométrica; devuelve (imagen, texto con parámetros)."""
    h, w = img.shape[:2]
    if nombre == "brillo_contraste":
        a, b = rng.uniform(0.7, 1.3), rng.uniform(-30, 30)
        return cv2.convertScaleAbs(img, alpha=a, beta=b), f"contraste={a:.2f},brillo={b:.0f}"
    if nombre == "gamma":
        g = rng.uniform(0.6, 1.6)
        lut = (255 * (np.arange(256) / 255) ** g).astype(np.uint8)
        return cv2.LUT(img, lut), f"gamma={g:.2f}"
    if nombre == "tono_saturación":
        dh, fs = int(rng.integers(-8, 9)), rng.uniform(0.7, 1.3)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.int32)
        hsv[..., 0] = (hsv[..., 0] + dh) % 180
        hsv[..., 1] = np.clip(hsv[..., 1] * fs, 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR), f"tono={dh:+d},sat={fs:.2f}"
    if nombre == "desenfoque":
        k = int(rng.choice([3, 5, 7]))
        if rng.random() < 0.5:
            return cv2.GaussianBlur(img, (k, k), 0), f"gauss_k={k}"
        ker = np.zeros((k, k), np.float32)
        if rng.random() < 0.5:
            ker[k // 2, :] = 1   # movimiento horizontal
        else:
            ker[:, k // 2] = 1   # movimiento vertical
        return cv2.filter2D(img, -1, ker / k), f"movimiento_k={k}"
    if nombre == "ruido":
        s = rng.uniform(3, 12)
        ruido = rng.normal(0, s, img.shape)
        return np.clip(img + ruido, 0, 255).astype(np.uint8), f"ruido_sigma={s:.1f}"
    if nombre == "sombra":
        if rng.random() < 0.5:  # viñeteado: oscurece hacia los bordes
            f = rng.uniform(0.4, 0.7)
            y, x = np.mgrid[0:h, 0:w]
            d = np.hypot((x - w / 2) / (w / 2), (y - h / 2) / (h / 2)) / np.sqrt(2)
            mask = 1 - (1 - f) * d ** 2
            return np.clip(img * mask[..., None], 0, 255).astype(np.uint8), f"viñeteado={f:.2f}"
        f, ang = rng.uniform(0.5, 0.8), rng.uniform(0, 2 * np.pi)  # sombra en degradado
        y, x = np.mgrid[0:h, 0:w]
        d = ((x - w / 2) * np.cos(ang) + (y - h / 2) * np.sin(ang)) / max(w, h)
        mask = np.clip(0.5 + d * 2, 0, 1) * (1 - f) + f
        return np.clip(img * mask[..., None], 0, 255).astype(np.uint8), f"sombra={f:.2f},ang={np.degrees(ang):.0f}°"
    if nombre == "jpeg":
        q = int(rng.integers(40, 71))
        _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR), f"jpeg_q={q}"
    raise ValueError(nombre)


def generar_variante(img, cajas, rng, sin_giros=False):
    """Combina 2-4 transformaciones al azar. Devuelve (imagen, cajas, texto).
    sin_giros=True quita rotación y perspectiva (dejan las cajas más grandes que la carta)."""
    h, w = img.shape[:2]
    todas = [g for g in GEOMETRICAS if not (sin_giros and g in ("rotación", "perspectiva"))] + FOTOMETRICAS
    elegidas = [todas[i] for i in rng.choice(len(todas), int(rng.integers(2, 5)), replace=False)]
    textos = []
    geo = [e for e in elegidas if e in GEOMETRICAS]
    if geo:
        M, t = geometria_aleatoria(rng, geo, w, h)
        img = cv2.warpPerspective(img, M, (w, h), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=GRIS)
        cajas = transformar_cajas(M, cajas, w, h)
        textos += t
    # el JPEG va el último: es la compresión "final" de la foto
    for nombre in sorted([e for e in elegidas if e in FOTOMETRICAS], key=lambda n: n == "jpeg"):
        img, t = aplicar_fotometrica(nombre, img, rng)
        textos.append(t)
    return img, cajas, "; ".join(textos)


# ---------------------------------------------------------------- entrada
def buscar_pares(entrada):
    """Lista (split, ruta_imagen, ruta_etiqueta) de todos los splits existentes."""
    pares = []
    for s in SPLITS:
        base = entrada / s if s else entrada
        if not (base / "images").is_dir():
            continue
        for img in sorted((base / "images").iterdir()):
            if img.suffix.lower() in EXT_IMG:
                pares.append((s, img, base / "labels" / (img.stem + ".txt")))
    return pares


def contar_cajas(pares):
    """Cuenta cajas por id de clase de la exportación (para el mensaje de error)."""
    c = Counter()
    for _, _, lab in pares:
        if lab.exists():
            for linea in lab.read_text(encoding="utf-8").splitlines():
                if linea.split():
                    c[int(float(linea.split()[0]))] += 1
    return c


# ------------------------------------------------------------------- main
def main(args):
    entrada, salida = Path(args.entrada), Path(args.salida)
    ruta_yaml = Path(args.yaml_entrada) if args.yaml_entrada else entrada / "data.yaml"
    names_ref = leer_nombres(args.yaml_ref)
    names_exp = leer_nombres(ruta_yaml)
    pares = buscar_pares(entrada)
    if args.sesiones:  # solo las fotos de esas sesiones (prefijo sXX_ del nombre)
        elegidas = set(args.sesiones.split(","))
        pares = [p for p in pares if p[1].name.split("_")[0] in elegidas]
    if not pares:
        sys.exit(f"ERROR: no hay imágenes en {entrada}")

    # Validar las clases ANTES de escribir nada
    try:
        remap = construir_remapeo(names_exp, names_ref, contar_cajas(pares))
    except ValueError as e:
        sys.exit(f"ERROR: {e}")

    # Protección: si la salida fuese la entrada (o una carpeta que la contiene),
    # --sobrescribir borraría las fotos originales anotadas.
    if salida.resolve() == entrada.resolve() or salida.resolve() in entrada.resolve().parents:
        sys.exit("ERROR: --salida no puede ser ni contener la carpeta de --entrada")
    if salida.exists() and any(salida.iterdir()):
        if not args.sobrescribir:
            sys.exit(f"ERROR: {salida} ya existe y no está vacía (usa --sobrescribir)")
        for sub in ("images", "labels"):
            shutil.rmtree(salida / sub, ignore_errors=True)
    (salida / "images").mkdir(parents=True, exist_ok=True)
    (salida / "labels").mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.semilla)
    filas, usados = [], set()
    for split, ruta_img, ruta_lab in pares:
        img = cv2.imread(str(ruta_img))
        if img is None:
            print(f"AVISO: no se pudo leer {ruta_img}, se salta")
            continue
        if not ruta_lab.exists():
            print(f"AVISO: {ruta_img.name} sin etiquetas, se salta")
            continue
        img = reducir(img, args.lado_max)  # antes de transformar: acelera y ahorra disco
        h, w = img.shape[:2]
        cajas = [(remap[c], *r) for c, *r in leer_etiquetas(ruta_lab, w, h)]
        if not cajas:
            print(f"AVISO: {ruta_img.name} sin cajas, se salta")
            continue
        nombre = ruta_img.stem
        if nombre in usados:  # mismo nombre en dos splits
            nombre = f"{split}_{nombre}"
        usados.add(nombre)
        rel = ruta_img.relative_to(entrada).as_posix()

        # Original (con etiquetas remapeadas)
        cv2.imwrite(str(salida / "images" / f"{nombre}_orig.jpg"), img,
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
        escribir_etiquetas(salida / "labels" / f"{nombre}_orig.txt", cajas, w, h)
        filas.append([f"{nombre}_orig.jpg", rel, "original"])

        # Variantes
        objetivo, n = int(rng.integers(args.min, args.max + 1)), 0
        for _ in range(objetivo):
            for _intento in range(10):  # si se pierden todas las cajas, se regenera
                v_img, v_cajas, texto = generar_variante(img, cajas, rng, args.sin_giros)
                if v_cajas:
                    break
            else:
                print(f"AVISO: una variante de {ruta_img.name} perdió todas las cajas, se salta")
                continue
            n += 1
            base = f"{nombre}_aug{n:02d}"
            cv2.imwrite(str(salida / "images" / f"{base}.jpg"), v_img,
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            escribir_etiquetas(salida / "labels" / f"{base}.txt", v_cajas, w, h)
            filas.append([f"{base}.jpg", rel, texto])
        print(f"{ruta_img.name}: {n} variantes")

    with open(salida / "procedencia.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["archivo_generado", "archivo_original", "transformaciones"])
        wr.writerows(filas)
    yaml.safe_dump({"path": salida.resolve().as_posix(), "test": "images",
                    "nc": len(names_ref), "names": names_ref},
                   open(salida / "data.yaml", "w", encoding="utf-8"), allow_unicode=True)
    print(f"Listo: {len(filas)} imágenes en {salida}")


# ------------------------------------------------------- autocomprobación
def _autocomprobacion():
    """Pruebas con asserts: geometría de cajas, remapeo por nombre y clase desconocida."""
    w = h = 200
    img = np.full((h, w, 3), 30, np.uint8)
    img[80:120, 80:120] = 255                      # cuadrado blanco = "carta"
    caja = [(0, 80.0, 80.0, 120.0, 120.0)]

    def bbox_blanco(im):  # caja real de los píxeles blancos tras deformar la imagen
        ys, xs = np.where(im.min(axis=2) > 128)
        return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1

    casos = {
        "traslación": matriz_geometrica(w, h, tx=0.05, ty=0.10),   # +10 px, +20 px
        "rotación": matriz_geometrica(w, h, angulo=10),
        "rot+tras+escala": matriz_geometrica(w, h, angulo=-8, escala=1.1, tx=0.04, ty=-0.03),
    }
    for nombre, M in casos.items():
        warp = cv2.warpPerspective(img, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=GRIS)
        esperado = bbox_blanco(warp)
        _, *obtenida = transformar_cajas(M, caja, w, h)[0]
        assert np.allclose(obtenida, esperado, atol=3), (nombre, obtenida, esperado)
    # traslación exacta conocida
    _, *t = transformar_cajas(casos["traslación"], caja, w, h)[0]
    assert np.allclose(t, [90, 100, 130, 140], atol=0.01), t
    # una caja que queda con <40 % visible de la imagen se descarta
    assert transformar_cajas(matriz_geometrica(w, h, tx=0.55), caja, w, h) == []

    # remapeo por nombre (otro orden y subconjunto)
    assert construir_remapeo(["QH", "10C"], ["10C", "QD", "QH"], {}) == {0: 2, 1: 0}
    try:
        construir_remapeo(["0", "10C"], ["10C"], {0: 7})
        raise AssertionError("debía fallar con clase desconocida")
    except ValueError as e:
        assert "'0'" in str(e) and "7 cajas" in str(e)

    # la reducción conserva la proporción y no toca imágenes pequeñas
    g = np.zeros((3000, 2000, 3), np.uint8)
    r = reducir(g, 1280)
    assert max(r.shape[:2]) == 1280 and abs(r.shape[1] / r.shape[0] - 2000 / 3000) < 0.002
    assert reducir(g, 0) is g and reducir(g, 4000) is g

    # una variante completa conserva el tamaño y cajas dentro de la imagen
    rng = np.random.default_rng(0)
    for _ in range(30):
        v, c, _ = generar_variante(img, caja, rng)
        assert v.shape == img.shape
        assert all(0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h for _, x1, y1, x2, y2 in c)
    # con sin_giros nunca se elige rotación ni perspectiva (el texto de cada variante lo delata)
    rng = np.random.default_rng(1)
    for _ in range(300):
        _, _, texto = generar_variante(img, caja, rng, sin_giros=True)
        assert "rot=" not in texto and "persp=" not in texto, texto
    print("Autocomprobación OK")


def parsear():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entrada", help="carpeta exportada de Roboflow (formato YOLO)")
    ap.add_argument("--yaml-entrada", help="data.yaml de la exportación (def.: <entrada>/data.yaml)")
    ap.add_argument("--yaml-ref", default="data/cartas/data.yaml", help="data.yaml con las 52 clases")
    ap.add_argument("--salida", default="data/propias/test_aumentado")
    ap.add_argument("--min", type=int, default=10, help="mín. de variantes por imagen")
    ap.add_argument("--max", type=int, default=15, help="máx. de variantes por imagen")
    ap.add_argument("--lado-max", type=int, default=1280,
                    help="reduce las imágenes cuyo lado mayor supere este valor (0 = no reducir)")
    ap.add_argument("--sesiones", help="sesiones a usar, separadas por comas (p. ej. s01,s02,s03); def.: todas")
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--sin-giros", action="store_true",
                    help="sin rotación ni perspectiva (solo escala, traslación y fotométricas)")
    ap.add_argument("--sobrescribir", action="store_true")
    ap.add_argument("--autocomprobar", action="store_true")
    return ap.parse_args()


if __name__ == "__main__":
    a = parsear()
    if a.autocomprobar:
        _autocomprobacion()
    elif not a.entrada:
        sys.exit("ERROR: falta --entrada (o usa --autocomprobar)")
    else:
        main(a)
