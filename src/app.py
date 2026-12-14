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
    lineas = [f"**{l}**" if l.startswith(("recomendación", "jugada")) else l for l in datos["lineas"]]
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
    #cabecera{background:transparent !important;display:flex;align-items:center;gap:24px;padding:8px 0}
    #cabecera img{height:120px}
    #cabecera p{color:#223C31;font-weight:400;margin:0}
    button.primary{background:#204232 !important;color:#D4DED6 !important;border-radius:12px}
    input[type=radio]:checked,input[type=checkbox]:checked{background-color:#9882CA !important;border-color:#9882CA !important}
    input[type=range]{accent-color:#9882CA}
    """


def construir(modelo):
    """Crea la interfaz, su tema y su css (ambos van en launch() en Gradio 6). Gradio se importa aquí para que procesar() no lo necesite."""
    import gradio as gr
    gr.set_static_paths([ESTATICO])
    lila = gr.themes.Color(c50="#f1ebf8", c100="#e3d9f1", c200="#d0c2e8", c300="#bba8dc", c400="#a995d3",
                           c500="#9882ca", c600="#7f69b0", c700="#665493", c800="#4d4070", c900="#352c4d", c950="#201a2f")
    tema = gr.themes.Base(primary_hue=lila, font=["Montserrat", "sans-serif"])
    with gr.Blocks(title="All-In Vision", delete_cache=(600, 600)) as demo:  # las fotos subidas se borran a los 10 min
        # El logo ya lleva el nombre y el subtítulo "YOLO · Visión Artificial · CEBANC"
        gr.HTML(f'<img src="{URL}/logo-horizontal.png" alt="All-In Vision"><p>{AYUDA}</p>', elem_id="cabecera")
        with gr.Tabs():
          with gr.Tab("Foto"):
            with gr.Row():
                with gr.Column():
                    foto = gr.Image(sources=["upload", "webcam"], type="numpy", label="Foto de la mesa")
                    juego = gr.Radio([("Póker", "poker"), ("Blackjack", "blackjack")],
                                     value="poker", label="Juego")
                    rivales = gr.Slider(1, 5, value=1, step=1, label="Rivales (solo póker)")
                    bote = gr.Number(value=0, minimum=0, label="Bote (solo póker)")
                    a_pagar = gr.Number(value=0, minimum=0, label="A pagar (solo póker)")
                    doblado = gr.Checkbox(value=False, label="He doblado (solo blackjack)")
                    voz = gr.Checkbox(value=True, label="Leer en voz alta")
                    boton = gr.Button("Analizar", variant="primary")
                with gr.Column():
                    salida = gr.Image(label="Resultado", type="numpy")
                    texto = gr.Markdown(elem_id="explicacion")
            frase = gr.Textbox(visible=False)
            boton.click(lambda i, j, r, b, a, d: procesar(i, j, r, modelo, b, a, d),
                        [foto, juego, rivales, bote, a_pagar, doblado],
                        [salida, texto, frase]).then(None, [frase, voz], None, js=JS_VOZ)
          with gr.Tab("Tiempo real"):
            # La cámara del navegador manda ~3 fotogramas/s; sin voz (se repetiría en cada fotograma)
            with gr.Row():
                with gr.Column():
                    # Cámara trasera del móvil y sin espejo (el texto de las cartas no debe invertirse)
                    cam = gr.Image(sources=["webcam"], streaming=True, type="numpy", label="Cámara",
                                   webcam_options=gr.WebcamOptions(mirror=False, constraints={"video": {"facingMode": "environment"}}))
                    juego_t = gr.Radio([("Póker", "poker"), ("Blackjack", "blackjack")],
                                       value="poker", label="Juego")
                    rivales_t = gr.Slider(1, 5, value=1, step=1, label="Rivales (solo póker)")
                    bote_t = gr.Number(value=0, minimum=0, label="Bote (solo póker)")
                    a_pagar_t = gr.Number(value=0, minimum=0, label="A pagar (solo póker)")
                    doblado_t = gr.Checkbox(value=False, label="He doblado (solo blackjack)")
                    reiniciar_t = gr.Button("Reiniciar (nueva mano)")
                with gr.Column():
                    salida_t = gr.Image(label="Resultado", type="numpy")
                    texto_t = gr.Markdown(elem_id="explicacion")
            estado = gr.State(None)  # votación y barra de ESTE usuario
            cam.stream(lambda i, j, r, b, a, s, d: transmitir(i, j, r, modelo, b, a, s, d),
                       [cam, juego_t, rivales_t, bote_t, a_pagar_t, estado, doblado_t], [salida_t, texto_t, estado],
                       stream_every=0.33, time_limit=120, concurrency_limit=1, show_progress="hidden")
            reiniciar_t.click(reiniciar, None, [salida_t, texto_t, estado])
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
