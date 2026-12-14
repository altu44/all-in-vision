"""App web (Gradio) para la demo en directo: foto de la mesa -> YOLO -> reglas -> recomendación.

Uso (dentro del contenedor):
    python src/app.py            # y abrir http://127.0.0.1:7860
"""
import argparse
import math
from pathlib import Path

import numpy as np

import cartas
import predecir

PESOS = "/proyecto/models/runs/mejora3_960/weights/best.pt"
AYUDA = ("Abajo de la foto, las cartas del jugador; arriba, la mesa (póker) o el crupier (blackjack). "
         "La voz la genera tu navegador: no se envía nada a servicios externos.")


def _analizar(imagen_rgb, juego, rivales, modelo, bote, a_pagar, votacion=None, valor_previo=None, doblado=False):
    """Parte común de Foto y Tiempo real. Devuelve (imagen_rgb_anotada, markdown, datos, valor_mostrado)."""
    # La imagen llega de la red: se rechazan formas raras y tamaños enormes antes de copiarla y dibujarla
    if imagen_rgb.ndim != 3 or imagen_rgb.shape[2] != 3 or max(imagen_rgb.shape[:2]) > 4000:
        raise ValueError("Imagen no válida o demasiado grande (máx. 4000 px por lado)")
    bote, a_pagar = (min(max(0.0, v), 1e9) if math.isfinite(v) else 0.0 for v in (float(bote or 0), float(a_pagar or 0)))  # nunca negativos, inf ni nan
    bgr = np.ascontiguousarray(imagen_rgb[:, :, ::-1])  # Gradio da RGB; YOLO y cv2 usan BGR
    resultado = modelo.predict(source=bgr, imgsz=960, device="cpu", verbose=False)[0]
    # Semilla fija y 2000 simulaciones; con votación (tiempo real) solo cuentan las cartas estables
    datos = predecir.analizar_datos(cartas.desde_yolo(resultado), juego, max(1, min(5, int(rivales))), 2000,  # acotado: la API de Gradio acepta cualquier número
                                    semilla=0, votacion=votacion,
                                    bote=bote, a_pagar=a_pagar,  # ya acotados arriba
                                    doblado=bool(doblado))
    anotada = np.ascontiguousarray(resultado.plot())
    objetivo = datos["prob"] if datos["prob"] is not None else datos["riesgo"]
    # Barra suave como en el vídeo (sube un 25 % hacia el valor real); sin estado previo, salta directa
    valor = objetivo if valor_previo is None or objetivo is None else valor_previo + 0.25 * (objetivo - valor_previo)
    predecir.dibujar_marcador(anotada, datos, valor)
    lineas = [f"**{l}**" if l.startswith(("recomendación", "jugada", "resultado")) else l for l in datos["lineas"]]
    md = "\n".join(f"- {l}" for l in lineas)
    if datos["porque"]:
        md += "\n\n**¿Por qué?**\n" + "\n".join(f"- {l}" for l in datos["porque"])
    if datos["jugadas"]:
        filas = ["| Jugada | Probabilidad |", "|---|---|"]
        for nombre, p in datos["jugadas"]:
            pct = "<0,1 %" if p < 0.001 else f"{p * 100:.1f} %".replace(".", ",")
            filas.append(f"| {nombre} | {pct} |")
        md += "\n\n**Probabilidad de cada jugada al river**\n\n" + "\n".join(filas)
    return anotada[:, :, ::-1], md, datos, valor


def procesar(imagen_rgb, juego, rivales, modelo, bote=0, a_pagar=0, doblado=False):
    """Devuelve (imagen_rgb_anotada, markdown, frase). Sin gradio, para poder probarla."""
    if imagen_rgb is None:
        return None, "Sube o haz una foto de la mesa primero.", ""
    img, md, datos, _ = _analizar(imagen_rgb, juego, rivales, modelo, bote, a_pagar, doblado=doblado)
    return img, md, datos["frase"]


def transmitir(imagen_rgb, juego, rivales, modelo, bote, a_pagar, estado, doblado=False):
    """Un fotograma de la cámara en directo. Devuelve (imagen, markdown, estado).

    El estado (por usuario) guarda la votación 3 de 5 y el valor de la barra; el Monte Carlo
    y la tabla de jugadas se recalculan solo si cambian las cartas estables (caché en predecir).
    """
    if imagen_rgb is None:
        return None, "Esperando la cámara…", estado
    if estado is None:
        estado = {"votacion": cartas.Votacion(5, 3), "valor": None}
    img, md, datos, estado["valor"] = _analizar(imagen_rgb, juego, rivales, modelo, bote, a_pagar,
                                                estado["votacion"], estado["valor"], doblado)
    return img, md, estado


def reiniciar():
    """Nueva mano: borra la votación y la barra (estado a None) y limpia la salida."""
    return None, "", None


# Habla en el navegador (SpeechSynthesis): recibe [frase, casilla]
JS_VOZ = """(frase, voz) => {
    window.speechSynthesis.cancel();
    if (voz && frase) {
        const u = new SpeechSynthesisUtterance(frase);
        u.lang = "es-ES";
        window.speechSynthesis.speak(u);
    }
}"""


def _abanico():
    """Abanico de 4 cartas planas en SVG (J, Q, K, A) con una caja de detección lila sobre el As, como en el logo."""
    cartas_svg = ""
    for ang, ind, palo, color in ((-24, "J", "♣", "#204232"), (-8, "Q", "♦", "#665493"),
                                  (8, "K", "♥", "#665493"), (24, "A", "♠", "#204232")):
        cartas_svg += (f'<g transform="rotate({ang})"><rect x="-42" y="-140" width="84" height="118" rx="10" fill="#fff" stroke="#88B0A7"/>'
                       f'<text x="-33" y="-118" font-size="18" font-weight="700" fill="{color}">{ind}</text>'
                       f'<text x="-33" y="-100" font-size="16" fill="{color}">{palo}</text>'
                       f'<text x="0" y="-62" font-size="40" text-anchor="middle" fill="{color}">{palo}</text></g>')
    # Caja de detección sobre el As (última carta, la de delante) con su etiqueta
    cartas_svg += ('<g transform="rotate(24)"><rect x="-46" y="-144" width="92" height="126" rx="6" fill="none" stroke="#9882CA" stroke-width="3"/>'
                   '<rect x="-46" y="-166" width="78" height="22" rx="4" fill="#fff" stroke="#9882CA" stroke-width="2"/>'
                   '<text x="-40" y="-150" font-size="12" font-weight="700" fill="#204232">A♠ 0.97</text></g>')
    return ('<svg class="abanico" viewBox="-10 -200 320 230" role="img" aria-label="Abanico de cartas con una detección">'
            f'<g transform="translate(150 20)">{cartas_svg}</g></svg>')


# El logo ya lleva el nombre y el subtítulo "YOLO · Visión Artificial · CEBANC"
def _cabecera_html():
    return (f'<div class="lobby"><div class="lobby-txt"><div class="logo-tarjeta"><img src="{URL}/logo-horizontal.png" alt="All-In Vision"></div>'
            '<h1 class="titular">Tu mesa, leída por YOLO</h1>'
            '<p class="subtitulo">Póker y blackjack: probabilidades y jugada al instante</p>'
            '<div class="chips"><span class="chip">+18</span><span class="chip">Sin dinero real</span>'
            f'<span class="chip">Funciona sin internet</span></div></div>{_abanico()}</div>')


PIE = (f'<p>{AYUDA}</p><p>All-In Vision · YOLO · Visión Artificial · CEBANC · '
       'Herramienta de aprendizaje: no usar en partidas con dinero real</p>')

ESTATICO = Path(__file__).resolve().parent / "estatico"  # logo y fuentes Montserrat locales (la demo funciona sin internet)
URL = "/gradio_api/file=" + ESTATICO.as_posix()  # así sirve Gradio 6 los ficheros permitidos con set_static_paths


def _css():
    """Marca All-In Vision: fuentes locales, fondo salvia, tarjetas blancas redondeadas y sin pie de Gradio."""
    caras = "".join(f"@font-face{{font-family:Montserrat;font-weight:{w};src:url({URL}/fuentes/Montserrat-{n}.ttf)}}"
                    for n, w in (("Light", 300), ("Regular", 400), ("Medium", 500), ("Bold", 700)))
    return caras + """
    .gradio-container{background:#D4DED6 !important;color:#1B2B22;font-family:Montserrat,sans-serif}
    .gradio-container .block,.gradio-container .form,.gradio-container p,.gradio-container li,
    .gradio-container span,.gradio-container td{color:#1B2B22}
    h1,h2,h3,label,label span,.block-title,button{font-weight:700;color:#204232}
    input,textarea,select{color:#1B2B22 !important;background:#fff !important}
    #explicacion{font-size:1.05rem;line-height:1.6;padding:14px 18px;border-left:6px solid #9882CA}
    #explicacion .prose,#explicacion .prose *{color:#1B2B22 !important}
    #explicacion strong,#explicacion .prose strong{color:#204232 !important;font-weight:700}
    #explicacion table{border-collapse:collapse;width:100%;margin-top:8px}
    #explicacion th,#explicacion td{padding:8px 12px;border:1px solid #d9d2e6}
    #explicacion .prose th{background:#204232 !important;color:#fff !important}
    #explicacion .prose tr:nth-child(even) td{background:#F1EBF8}
    .gradio-container .block,.gradio-container .form{background:#fff;border:0;border-radius:18px;box-shadow:none}
    button.primary{background:#204232 !important;color:#D4DED6 !important;border-radius:12px}
    input[type=radio]:checked,input[type=checkbox]:checked{background-color:#9882CA !important;border-color:#9882CA !important}
    input[type=range]{accent-color:#9882CA}

    /* --- Cabecera "lobby": tapete verde con logo, titular, abanico de cartas y chips --- */
    #cabecera{background:#204232 !important;border-radius:22px;padding:0 !important;overflow:hidden;
      background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='120' height='120'%3E%3Cg fill='%23D4DED6' fill-opacity='.06' font-size='34' font-family='sans-serif'%3E%3Ctext x='10' y='40'%3E%E2%99%A0%3C/text%3E%3Ctext x='70' y='60'%3E%E2%99%A5%3C/text%3E%3Ctext x='15' y='105'%3E%E2%99%A6%3C/text%3E%3Ctext x='75' y='112'%3E%E2%99%A3%3C/text%3E%3C/g%3E%3C/svg%3E") !important}
    #cabecera .lobby{display:flex;align-items:center;justify-content:space-between;gap:24px;padding:28px 32px}
    #cabecera .lobby-txt{flex:1 1 380px;min-width:0}
    #cabecera .logo-tarjeta{display:inline-block;background:#D4DED6;border-radius:16px;padding:10px 16px;margin-bottom:18px}
    #cabecera .logo-tarjeta img{height:72px;display:block}
    #cabecera h1.titular{font-size:2.6rem;line-height:1.1;font-weight:700;color:#D4DED6 !important;margin:0 0 10px}
    #cabecera p.subtitulo{font-size:1.1rem;font-weight:300;color:#D4DED6 !important;margin:0 0 18px}
    #cabecera .chips{display:flex;flex-wrap:wrap;gap:8px}
    #cabecera .chip{border:1.5px solid #88B0A7;border-radius:999px;padding:5px 14px;font-size:.85rem;font-weight:500;color:#D4DED6 !important}
    #cabecera .abanico{flex:0 1 330px;width:330px;max-width:100%;height:auto}
    #cabecera .abanico text{font-family:Montserrat,'Segoe UI Symbol',sans-serif}

    /* --- Pestañas como pastillas --- */
    .tab-container,.tab-wrapper{border:0 !important}
    .tab-container::after{display:none !important}
    button[role=tab]{border-radius:999px !important;padding:10px 26px !important;font-size:1.05rem;font-weight:700;
      color:#204232 !important;background:#fff !important;border:2px solid #204232 !important;margin-right:10px}
    button[role=tab].selected,button[role=tab][aria-selected=true]{background:#204232 !important;color:#D4DED6 !important}

    /* --- Selector de juego como dos fichas grandes --- */
    .fichas .wrap{display:grid !important;grid-template-columns:1fr 1fr;gap:12px}
    .fichas label{display:flex;justify-content:center;align-items:center;min-height:64px;border:3px solid #D0E3D0 !important;
      border-radius:18px !important;background:#fff !important;font-size:1.2rem;cursor:pointer;color:#204232}
    .fichas label span{font-size:1.2rem;font-weight:700;color:#204232 !important}
    .fichas label input{position:absolute;opacity:0;pointer-events:none}
    .fichas label:has(input:checked){border-color:#9882CA !important;background:#F1EBF8 !important}
    .fichas label:focus-within{outline:3px solid #10495A;outline-offset:2px}

    /* --- Botones: Analizar como ficha de casino; secundarios con borde verde --- */
    button.primary.ficha{font-size:1.25rem;letter-spacing:.18em;text-transform:uppercase;padding:18px 24px;border-radius:999px !important;
      outline:2px dashed #D4DED6;outline-offset:-8px;transition:transform .15s,box-shadow .15s}
    button.primary.ficha:hover{transform:translateY(-2px);box-shadow:0 4px 10px rgba(32,66,50,.25)}
    button.secondary{background:#fff !important;color:#204232 !important;border:2px solid #204232 !important;border-radius:999px !important}

    /* --- Resultado: marcador y panel del crupier --- */
    .tarjeta-resultado{gap:0 !important}
    .marcador-caja,.marcador-caja .html-container{padding:0 !important;background:transparent !important}
    .tarjeta-resultado .image-container,.tarjeta-resultado .block:has(.image-container){border-radius:0 0 18px 18px}
    span[data-testid=block-info]{font-weight:700;color:#204232}
    button[role=tab]::after{display:none !important}
    .marcador{background:#204232;color:#D4DED6 !important;letter-spacing:.25em;font-weight:700;text-align:center;
      padding:10px;border-radius:18px 18px 0 0}
    #explicacion{background:#fff;border-radius:0 0 18px 18px;margin-top:12px}
    #explicacion li:first-child strong,#explicacion strong{font-size:1.25rem}
    #explicacion table strong{font-size:inherit}

    /* --- Pie --- */
    #pie{background:transparent !important;text-align:center;font-size:.8rem;color:#223C31 !important;padding:6px 0 18px}

    @media (max-width:640px){
      .gradio-container{padding-left:12px !important;padding-right:12px !important;min-width:0 !important}
      .gradio-container .row,.gradio-container .column{min-width:0 !important;max-width:100% !important}
      #cabecera .lobby{padding:18px 16px}
      #cabecera .abanico{display:none}
      #cabecera h1.titular{font-size:1.6rem}
      #cabecera .logo-tarjeta img{height:52px}
      button[role=tab]{padding:8px 16px !important;font-size:.95rem;margin-right:6px}
      button.primary,button.secondary{width:100%}
      button.primary.ficha{letter-spacing:.1em}
    }
    """


def construir(modelo):
    """Crea la interfaz, su tema y su css (ambos van en launch() en Gradio 6). Gradio se importa aquí para que procesar() no lo necesite."""
    import gradio as gr
    gr.set_static_paths([ESTATICO])
    lila = gr.themes.Color(c50="#f1ebf8", c100="#e3d9f1", c200="#d0c2e8", c300="#bba8dc", c400="#a995d3",
                           c500="#9882ca", c600="#7f69b0", c700="#665493", c800="#4d4070", c900="#352c4d", c950="#201a2f")
    tema = gr.themes.Base(primary_hue=lila, font=["Montserrat", "sans-serif"])
    with gr.Blocks(title="All-In Vision", delete_cache=(600, 600)) as demo:  # las fotos subidas se borran a los 10 min
        gr.HTML(_cabecera_html(), elem_id="cabecera")
        with gr.Tabs():
          with gr.Tab("📷 Foto"):
            with gr.Row():
                with gr.Column():
                    foto = gr.Image(sources=["upload", "webcam"], type="numpy", label="Foto de la mesa", height="60vh")
                    juego = gr.Radio([("♠ Póker", "poker"), ("♥ Blackjack", "blackjack")],
                                     value="poker", label="Juego", elem_classes=["fichas"])
                    rivales = gr.Slider(1, 5, value=1, step=1, label="Rivales (solo póker)")
                    bote = gr.Number(value=0, minimum=0, label="Bote (solo póker)")
                    a_pagar = gr.Number(value=0, minimum=0, label="A pagar (solo póker)")
                    doblado = gr.Checkbox(value=False, label="He doblado (solo blackjack)")
                    voz = gr.Checkbox(value=True, label="Leer en voz alta")
                    boton = gr.Button("Analizar", variant="primary", elem_classes=["ficha"])
                with gr.Column(elem_classes=["tarjeta-resultado"]):
                    gr.HTML('<div class="marcador">RESULTADO</div>', elem_classes=["marcador-caja"])
                    salida = gr.Image(show_label=False, type="numpy", height="60vh")
                    texto = gr.Markdown(elem_id="explicacion")
            frase = gr.Textbox(visible=False)
            boton.click(lambda i, j, r, b, a, d: procesar(i, j, r, modelo, b, a, d),
                        [foto, juego, rivales, bote, a_pagar, doblado],
                        [salida, texto, frase]).then(None, [frase, voz], None, js=JS_VOZ)
          with gr.Tab("🎥 Tiempo real"):
            # La cámara del navegador manda ~3 fotogramas/s; sin voz (se repetiría en cada fotograma)
            with gr.Row():
                with gr.Column():
                    # Cámara trasera del móvil y sin espejo (el texto de las cartas no debe invertirse)
                    cam = gr.Image(sources=["webcam"], streaming=True, type="numpy", label="Cámara", height="60vh",
                                   webcam_options=gr.WebcamOptions(mirror=False, constraints={"video": {"facingMode": "environment"}}))
                    juego_t = gr.Radio([("♠ Póker", "poker"), ("♥ Blackjack", "blackjack")],
                                       value="poker", label="Juego", elem_classes=["fichas"])
                    rivales_t = gr.Slider(1, 5, value=1, step=1, label="Rivales (solo póker)")
                    bote_t = gr.Number(value=0, minimum=0, label="Bote (solo póker)")
                    a_pagar_t = gr.Number(value=0, minimum=0, label="A pagar (solo póker)")
                    doblado_t = gr.Checkbox(value=False, label="He doblado (solo blackjack)")
                    reiniciar_t = gr.Button("Reiniciar (nueva mano)")
                with gr.Column(elem_classes=["tarjeta-resultado"]):
                    gr.HTML('<div class="marcador">RESULTADO</div>', elem_classes=["marcador-caja"])
                    salida_t = gr.Image(show_label=False, type="numpy", height="60vh")
                    texto_t = gr.Markdown(elem_id="explicacion")
            estado = gr.State(None)  # votación y barra de ESTE usuario
            cam.stream(lambda i, j, r, b, a, s, d: transmitir(i, j, r, modelo, b, a, s, d),
                       [cam, juego_t, rivales_t, bote_t, a_pagar_t, estado, doblado_t], [salida_t, texto_t, estado],
                       stream_every=0.33, time_limit=120, concurrency_limit=1, show_progress="hidden")
            reiniciar_t.click(reiniciar, None, [salida_t, texto_t, estado])
        gr.HTML(PIE, elem_id="pie")
    demo.queue(max_size=10)  # cola acotada: nadie puede acumular peticiones sin fin
    return demo, tema, _css()


def crear_certificado(carpeta, ips=()):
    """Genera (en cada arranque) clave RSA y certificado autofirmado de 30 días; devuelve (cert, clave).
    El SAN lleva 127.0.0.1, localhost y las IPs dadas. La carpeta debe estar FUERA del repo."""
    import datetime
    import ipaddress
    import os
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    clave = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    nombre = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "All-In Vision")])
    san = [x509.DNSName("localhost")] + [x509.IPAddress(ipaddress.ip_address(i)) for i in dict.fromkeys(["127.0.0.1", *ips])]
    ahora = datetime.datetime.now(datetime.timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(nombre).issuer_name(nombre).public_key(clave.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(ahora - datetime.timedelta(minutes=5))
            .not_valid_after(ahora + datetime.timedelta(days=30))
            .add_extension(x509.SubjectAlternativeName(san), critical=False)
            .sign(clave, hashes.SHA256()))
    f_cert, f_clave = carpeta / "cert.pem", carpeta / "clave.pem"
    f_cert.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    # la clave se crea ya con permisos 600 (sin ventana en la que otros usuarios puedan leerla)
    fd = os.open(f_clave, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(clave.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.TraditionalOpenSSL,
                                    serialization.NoEncryption()))
    os.chmod(f_clave, 0o600)  # por si el archivo ya existía con otros permisos
    return str(f_cert), str(f_clave)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pesos", default=PESOS)
    ap.add_argument("--puerto", type=int, default=7860)
    ap.add_argument("--https", action="store_true", help="sirve por HTTPS con certificado autofirmado (la cámara del móvil lo exige)")
    ap.add_argument("--ips", default="", help="IPs del PC para el certificado, separadas por comas")
    args = ap.parse_args()
    from ultralytics import YOLO  # el modelo se carga una sola vez, al arrancar
    ssl = {}
    if args.https:
        cert, clave = crear_certificado("/tmp/allinvision_tls", [i.strip() for i in args.ips.split(",") if i.strip()])
        # ssl_verify=False: Gradio se autocomprueba por HTTPS en local y no se fía de un certificado autofirmado
        ssl = dict(ssl_certfile=cert, ssl_keyfile=clave, ssl_verify=False)
    # 0.0.0.0 hace falta dentro del contenedor; quién entra lo decide el puerto publicado en compose
    demo, tema, css = construir(YOLO(args.pesos))
    demo.launch(server_name="0.0.0.0", server_port=args.puerto, theme=tema, css=css, footer_links=[], **ssl,
                max_file_size="10mb",  # una foto de móvil ocupa menos; evita que una subida enorme tumbe la demo
                pwa=True, favicon_path=str(ESTATICO / "icono.png"), head=CABECERA_MOVIL)  # instalable en el móvil


# Para que, añadida a la pantalla de inicio, se abra a pantalla completa y con los colores de la marca
CABECERA_MOVIL = f"""
<meta name="theme-color" content="#204232">
<meta name="mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-title" content="All-In Vision">
<link rel="apple-touch-icon" href="{URL}/icono.png">
<script>
  // En el móvil, al tocar "subir foto" se abre directamente la cámara trasera (en el PC no cambia nada).
  // Gradio crea el campo de archivo más tarde, así que se vigila la página hasta que aparece.
  new MutationObserver(() => {{
    // Forzar tema claro: con el móvil en modo oscuro Gradio pone texto claro sobre nuestras tarjetas blancas
    document.body && document.body.classList.remove('dark');
    document.querySelectorAll('input[type=file]').forEach(i => {{
      if (!i.hasAttribute('capture')) {{ i.setAttribute('accept', 'image/*'); i.setAttribute('capture', 'environment'); }}
    }});
  }}).observe(document.documentElement, {{ childList: true, subtree: true }});
</script>
"""


if __name__ == "__main__":
    main()
