"""Convierte docs/informe.md en docs/informe.pdf maquetado (portada, índice, cuerpo).

Pasos:
  1. Markdown -> HTML con mistune, que está dentro del contenedor Docker (en Windows no hay librería).
  2. HTML -> PDF con Chrome en modo headless (admite márgenes de página CSS y marcadores).
  3. El índice necesita el número de página real de cada apartado: se genera el PDF con "00",
     se leen los marcadores del PDF (parser mínimo con re) y se regenera con los números reales.

Uso (desde la raíz del repo):  python docs/generar_informe.py [--html]
  --html  conserva el HTML intermedio docs/informe.html
Solo usa la librería estándar. Variable de entorno CHROME para cambiar la ruta de Chrome.
"""
import html
import os
import re
import subprocess
import sys
import unicodedata
import urllib.parse
from pathlib import Path

DOCS = Path(__file__).resolve().parent
RAIZ_REPO = DOCS.parent
MD = DOCS / "informe.md"
PDF = DOCS / "informe.pdf"
HTML = DOCS / "informe.html"  # va en docs/ para que las rutas relativas de las imágenes resuelvan
CHROME = os.environ.get("CHROME", r"C:\Program Files\Google\Chrome\Application\chrome.exe")

CSS = """
@page { size: A4; margin: 28mm 20mm 22mm 20mm;
  @top-left { content: url("LOGO_URI"); vertical-align: middle; }
  @top-right { content: "All-In Vision · Informe técnico"; font: 600 8pt Montserrat, Inter, Arial, sans-serif; color: #204232; }
  @bottom-left { content: "Julen Altuna Torres y Daniel Magariño Baranda"; font: 400 8pt Montserrat, Inter, Arial, sans-serif; color: #204232; }
  @bottom-right { content: "Página " counter(page) " de " counter(pages); font: 400 8pt Montserrat, Inter, Arial, sans-serif; color: #204232; }
}
/* La portada va a sangre, sin encabezado ni pie */
@page :first { margin: 0; @top-left { content: none; } @top-right { content: none; } @bottom-left { content: none; } @bottom-right { content: none; } }
:root { --fondo:#D4DED6; --verde:#204232; --sub:#223C31; --lila:#9882CA; --azul:#10495A; --apoyo:#88B0A7; --claro:#D0E3D0; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { font-family: Montserrat, Inter, Arial, sans-serif; color: var(--verde); font-size: 9.6pt; line-height: 1.5; margin: 0; }

/* Portada */
.portada { width: 210mm; height: 297mm; background: var(--fondo); position: relative; overflow: hidden; break-after: page; }
.portada .logo { position: absolute; top: 45mm; left: 25mm; width: 160mm; }
.portada .logo svg { width: 100%; height: auto; display: block; }
.portada .txt { position: absolute; top: 135mm; left: 25mm; right: 25mm; }
.portada .t1 { font-size: 34pt; font-weight: 800; margin: 0 0 4mm; }
.portada .t2 { font-size: 15pt; font-weight: 300; color: var(--sub); margin: 0 0 14mm; }
.portada .aut { font-size: 11pt; font-weight: 600; margin: 0 0 2mm; }
.portada .cur { font-size: 10pt; color: var(--sub); margin: 0 0 2mm; }
.portada .borrador { position: absolute; top: 20mm; right: 25mm; background: var(--lila); color: #fff; font-size: 9pt; font-weight: 700; letter-spacing: 2px; padding: 1.5mm 4mm; border-radius: 1mm; }

/* Índice */
.indice { break-after: page; }
.indice .titulo { font-size: 20pt; font-weight: 800; margin: 0 0 8mm; padding-bottom: 1mm; border-bottom: 1.5px solid var(--apoyo); }
.indice a { display: flex; align-items: baseline; color: var(--verde); text-decoration: none; margin: 0 0 2mm; }
.indice a.h2 { font-weight: 700; margin-top: 3mm; }
.indice a.h3 { padding-left: 8mm; font-weight: 400; font-size: 9pt; }
.indice .pts { flex: 1; border-bottom: 1.5px dotted var(--apoyo); margin: 0 2mm; }
.indice .pag { font-weight: 600; }

/* Cuerpo */
h2 { font-size: 15pt; font-weight: 800; margin: 0 0 4mm; padding-bottom: 1mm; border-bottom: 1.5px solid var(--apoyo); break-before: page; break-after: avoid; }
h2.primero { break-before: auto; }
h3 { font-size: 11pt; font-weight: 700; color: var(--sub); margin: 6mm 0 2mm; break-after: avoid; }
p { margin: 0 0 2.4mm; }
a { color: var(--azul); }
ul, ol { margin: 0 0 2.4mm; padding-left: 6mm; }
li { margin-bottom: 1mm; }
blockquote { background: var(--claro); border-left: 3px solid var(--lila); padding: 3mm 4mm; margin: 3mm 0; }
blockquote p:last-child { margin-bottom: 0; }
code { background: var(--claro); padding: 0 1mm; border-radius: 0.8mm; font-family: Consolas, monospace; font-size: 8.6pt; }
pre { background: var(--claro); padding: 3mm; border-radius: 1mm; white-space: pre-wrap; break-inside: avoid; }
pre code { padding: 0; }
table { width: 100%; border-collapse: collapse; margin: 2mm 0 3mm; }
tr { break-inside: avoid; }
th { background: var(--verde); color: var(--fondo); text-align: left; font-weight: 600; padding: 2mm 3mm; font-size: 9pt; }
td { border-bottom: 1px solid var(--apoyo); padding: 2.2mm 3mm; vertical-align: top; }
tr:nth-child(even) td { background: #EEF3EF; }
hr { border: 0; border-top: 1px solid var(--apoyo); margin: 4mm 0; }
.pend { background: rgba(165, 162, 191, 0.35); padding: 0 1mm; border-radius: 0.8mm; }
figure { margin: 3mm 0; break-inside: avoid; text-align: center; }
figure img { max-width: 100%; }
figure.doble img { max-width: 48%; }
figcaption { font-size: 8pt; color: var(--sub); margin-top: 1mm; }
"""


def md_a_html(md: str) -> str:
    """Convierte Markdown en HTML usando mistune dentro del contenedor Docker."""
    try:
        r = subprocess.run(
            ["docker", "compose", "exec", "-T", "jupyter", "python", "-c",
             "import sys,mistune; sys.stdout.write(mistune.html(sys.stdin.read()))"],
            input=md, capture_output=True, text=True, encoding="utf-8", cwd=RAIZ_REPO, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        sys.exit(f"Error al convertir el Markdown: arranca Docker con docker compose up -d\n{getattr(e, 'stderr', e)}")
    return r.stdout


def slug(texto: str) -> str:
    """Identificador simple para los enlaces: sin tildes, minúsculas y guiones."""
    s = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def añadir_ids(cuerpo: str):
    """Pone id a cada h2/h3 y devuelve (html, lista de (nivel, id, título))."""
    apartados, usados = [], set()

    def sustituir(m):
        nivel, contenido = m.group(1), m.group(2)
        titulo = html.unescape(re.sub(r"<[^>]+>", "", contenido))
        ident, n = slug(titulo), 2
        while ident in usados:  # evita ids repetidos
            ident, n = f"{slug(titulo)}-{n}", n + 1
        usados.add(ident)
        apartados.append((int(nivel), ident, titulo))
        # el primer h2 no fuerza salto de página (ya viene tras el índice)
        clase = ' class="primero"' if len(apartados) == 1 else ""
        return f'<h{nivel} id="{ident}"{clase}>{contenido}</h{nivel}>'

    return re.sub(r"<h([23])>(.*?)</h\1>", sustituir, cuerpo, flags=re.S), apartados


def uri_logo_pequeño() -> str:
    """SVG del logo reducido y codificado para usarlo en @top-left (Chrome ignora el width/height del CSS)."""
    svg = (DOCS / "assets" / "logo-mark.svg").read_text(encoding="utf-8")
    svg = re.sub(r'width="240" height="260"', 'width="9mm" height="9.75mm"', svg, count=1)
    return "data:image/svg+xml;utf8," + urllib.parse.quote(svg, safe="")


def logo_portada() -> str:
    """Logo horizontal incrustado inline (así usa Montserrat); se quita el width/height fijo."""
    svg = (DOCS / "assets" / "logo-horizontal.svg").read_text(encoding="utf-8")
    return re.sub(r'(<svg[^>]*?) width="\d+" height="\d+"', r"\1", svg, count=1)


def construir_html(md: str, paginas: dict) -> tuple:
    """Monta el HTML completo. `paginas` mapea id -> número de página (vacío = '00')."""
    # Se omite lo anterior al primer "## " (título, autores y nota de borrador van en la portada)
    m = re.search(r"^## ", md, flags=re.M)
    cuerpo_md = md[m.start():]
    cuerpo, apartados = añadir_ids(md_a_html(cuerpo_md))
    # Resalta los huecos [pendiente...] y [completar...] que mistune deja en <strong>
    cuerpo = re.sub(r"<strong>(\[(?:pendiente|completar)[^<]*)</strong>", r'<strong class="pend">\1</strong>', cuerpo)

    borrador = '<div class="borrador">BORRADOR</div>' if re.search(r"\[(pendiente|completar)", md) else ""
    filas = "".join(
        f'<a class="h{n}" href="#{i}"><span>{html.escape(t)}</span><span class="pts"></span>'
        f'<span class="pag">{paginas.get(i, "00")}</span></a>' for n, i, t in apartados)

    doc = f"""<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8"><title>Informe técnico · All-In Vision</title>
<link href="https://fonts.googleapis.com/css2?family=Montserrat:wght@300;400;600;700;800&display=swap" rel="stylesheet">
<style>{CSS.replace("LOGO_URI", uri_logo_pequeño())}</style></head><body>
<div class="portada">{borrador}
  <div class="logo">{logo_portada()}</div>
  <div class="txt">
    <p class="t1">Informe técnico</p>
    <p class="t2">Detección de cartas con YOLO para póker y blackjack</p>
    <p class="aut">Julen Altuna Torres y Daniel Magariño Baranda</p>
    <p class="cur">Especialización en IA y Big Data · SAA, Unidad 5 · CEBANC</p>
    <p class="cur">Diciembre de 2026</p>
  </div>
</div>
<div class="indice"><div class="titulo">Índice</div>{filas}</div>
{cuerpo}
</body></html>"""
    return doc, apartados


def generar_pdf(doc: str):
    """Escribe el HTML intermedio y lo imprime a PDF con Chrome headless."""
    HTML.write_text(doc, encoding="utf-8")
    # Se borra el PDF anterior: si estaba abierto en un visor, Chrome no puede sobrescribirlo
    # y sin esto daríamos por bueno el PDF viejo.
    try:
        PDF.unlink(missing_ok=True)
    except PermissionError:
        sys.exit("No se puede sobrescribir docs/informe.pdf: ciérralo en el visor de PDF y vuelve a ejecutar.")
    r = subprocess.run(
        [CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--generate-pdf-document-outline",
         "--virtual-time-budget=5000", f"--print-to-pdf={PDF}", str(HTML)],
        capture_output=True, text=True)
    if r.returncode != 0 or not PDF.exists():
        sys.exit(f"Chrome falló ({CHROME}):\n{r.stderr}")


def paginas_de_marcadores(ruta: Path) -> tuple:
    """Parser mínimo de PDF: devuelve (nº de páginas, lista de nº de página de cada marcador, en orden)."""
    txt = ruta.read_bytes().decode("latin-1")
    objs = {int(n): c for n, c in re.findall(r"(?<!\d)(\d+) 0 obj(.*?)endobj", txt, flags=re.S)}
    ref = lambda patron, c: (lambda m: int(m.group(1)) if m else None)(re.search(patron + r"\s+(\d+) 0 R", c))

    # Páginas en orden: recorrido en profundidad del árbol /Pages desde /Root
    raiz = int(re.search(r"/Root (\d+) 0 R", txt).group(1))
    orden = []

    def recorrer(n):
        c = objs[n]
        if re.search(r"/Type\s*/Pages\b", c):
            kids = re.search(r"/Kids\s*\[(.*?)\]", c, flags=re.S).group(1)
            for k in re.findall(r"(\d+) 0 R", kids):
                recorrer(int(k))
        else:
            orden.append(n)

    recorrer(ref(r"/Pages", objs[raiz]))
    indice_pagina = {n: i + 1 for i, n in enumerate(orden)}

    # Marcadores: /Outlines -> /First y /Next en orden, profundidad primero
    resultado = []

    def marcador(n):
        while n is not None:
            c = objs[n]
            d = re.search(r"/Dest\s*\[\s*(\d+) 0 R", c)
            resultado.append(indice_pagina[int(d.group(1))] if d else None)
            hijo = ref(r"/First", c)
            if hijo:
                marcador(hijo)
            n = ref(r"/Next", c)

    primero = ref(r"/First", objs[ref(r"/Outlines", objs[raiz])])
    marcador(primero)
    return len(orden), resultado


def main():
    md = MD.read_text(encoding="utf-8")
    try:
        # Pasada 1: números "00"; pasada 2: números reales; se repite hasta que los números no cambien
        paginas = {}
        for _ in range(3):
            doc, apartados = construir_html(md, paginas)
            generar_pdf(doc)
            total, marc = paginas_de_marcadores(PDF)
            if len(marc) < len(apartados):
                sys.exit(f"Los marcadores del PDF ({len(marc)}) no coinciden con los apartados ({len(apartados)})")
            marc = marc[len(marc) - len(apartados):]  # si Chrome añade un marcador raíz (<title>), sobra al principio
            nuevas = {i: str(p) for (_, i, _), p in zip(apartados, marc)}
            estable = nuevas == paginas  # el índice que se acaba de imprimir ya era el correcto
            paginas = nuevas
            if estable:
                break
        else:
            sys.exit("El número de páginas no se estabiliza")
    finally:
        if "--html" not in sys.argv:
            HTML.unlink(missing_ok=True)
    print(f"PDF generado: docs/informe.pdf ({total} páginas)")


if __name__ == "__main__":
    main()
