"""App web (Gradio) para la demo en directo: foto de la mesa -> YOLO -> reglas -> recomendación.

Uso (dentro del contenedor):
    python src/app.py            # y abrir http://127.0.0.1:7860
"""
import argparse
import html
import math
from pathlib import Path

import numpy as np

import cartas
import predecir

PESOS = "/proyecto/models/runs/mejora5_aumento/weights/best.pt"
AYUDA = ("Abajo de la foto, las cartas del jugador; arriba, la mesa (póker) o el crupier (blackjack). "
         "La voz la genera tu navegador: no se envía nada a servicios externos.")


def _analizar(imagen_rgb, juego, rivales, modelo, bote, a_pagar, votacion=None, valor_previo=None, doblado=False):
    """Parte común de Foto y Tiempo real. Devuelve (imagen_rgb_anotada, markdown, datos, valor_mostrado)."""
    # La imagen llega de la red: se rechazan formas raras y tamaños enormes antes de copiarla y dibujarla
    if imagen_rgb.ndim != 3 or imagen_rgb.shape[2] != 3 or max(imagen_rgb.shape[:2]) > 10000:  # 10000: caben las fotos de móvil (4032 px en 12 MP, ~8160 en 50 MP)
        raise ValueError("Imagen no válida o demasiado grande (máx. 10000 px por lado)")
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
    return anotada[:, :, ::-1], _resultado_html(datos), datos, valor


def _resultado_html(datos):
    """Tarjeta blanca de recomendación + tarjeta de probabilidades + líneas de detalle, todo en HTML.

    Todo texto que viene del análisis pasa por html.escape (las clases de carta llegan del modelo)."""
    e = html.escape
    html_ = ""
    estado, accion = datos["estado"], datos["accion"]
    if estado != "esperando" or accion:
        if accion:
            titulo = accion.capitalize()
        elif estado == "aviso":
            titulo = "Vuelve a enfocar"
        else:
            titulo = datos["frase"].rstrip(".")  # blackjack sin acción: ¡Ganas!, has doblado, te has pasado…
        # Dato en píldora y barra: probabilidad de ganar (póker) o de pasarse si pides (blackjack)
        if datos["prob"] is not None:
            pct, texto = datos["prob"], "de ganar"
        elif datos["riesgo"] is not None and accion:
            pct, texto = datos["riesgo"], "de pasarte"
        else:
            pct = texto = None
        pildora = barra = ""
        if pct is not None:
            n = round(pct * 100)
            pildora = f'<span class="pildora">{n} % {texto}</span>'
            barra = f'<div class="barra"><i style="width:{n}%"></i></div>'
        porque = " ".join(datos["porque"]) if datos["porque"] else ""
        html_ += (f'<div class="tarjeta-blanca"><div class="reco-cab"><div><small>RECOMENDACIÓN</small>'
                  f'<b class="reco{" larga" if len(titulo) > 18 else ""}">{e(titulo)}</b></div>{pildora}</div>{barra}'
                  + (f'<p class="porque"><strong>¿Por qué?</strong> {e(porque)}</p>' if porque else "") + '</div>')
    if datos["jugadas"]:
        filas = ""
        for nombre, p in datos["jugadas"]:
            pct = "<0,1 %" if p < 0.001 else f"{p * 100:.1f} %".replace(".", ",")
            filas += (f'<div class="fila"><span>{e(nombre)}</span><div class="barra"><i style="width:{max(p * 100, 1):.1f}%"></i></div>'
                      f'<span class="num">{e(pct)}</span></div>')
        html_ += f'<div class="tarjeta-blanca"><h4>Probabilidad de cada jugada al river</h4>{filas}</div>'
    # Líneas de detalle (jugador/mesa, avisos, crupier, resultado) en un bloque secundario legible
    html_ += '<ul class="detalle">' + "".join(f"<li>{e(l)}</li>" for l in datos["lineas"]) + "</ul>"
    return html_


def procesar(imagen_rgb, juego, rivales, modelo, bote=0, a_pagar=0, doblado=False):
    """Devuelve (imagen_rgb_anotada, html, frase). Sin gradio, para poder probarla."""
    if imagen_rgb is None:
        return None, '<p class="detalle">Sube o haz una foto de la mesa primero.</p>', ""
    img, md, datos, _ = _analizar(imagen_rgb, juego, rivales, modelo, bote, a_pagar, doblado=doblado)
    return img, md, datos["frase"]


def transmitir(imagen_rgb, juego, rivales, modelo, bote, a_pagar, estado, doblado=False):
    """Un fotograma de la cámara en directo. Devuelve (imagen, markdown, estado).

    El estado (por usuario) guarda la votación 3 de 5 y el valor de la barra; el Monte Carlo
    y la tabla de jugadas se recalculan solo si cambian las cartas estables (caché en predecir).
    """
    if imagen_rgb is None:
        return None, '<p class="detalle">Esperando la cámara…</p>', estado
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


def _logo():
    """Marca pequeña: carta salvia con ♠ dentro de un marco lila discontinuo."""
    return ('<svg class="logo" viewBox="0 0 40 40" aria-hidden="true"><rect x="1.5" y="1.5" width="37" height="37" rx="7" fill="none" '
            'stroke="#9882CA" stroke-width="1.5" stroke-dasharray="4 3"/><rect x="11" y="8" width="18" height="24" rx="3" fill="#D4DED6"/>'
            '<text x="20" y="26" font-size="14" text-anchor="middle" fill="#204232">♠</text></svg>')


def _barra_html():
    """Barra superior fija: marca a la izquierda e insignias a la derecha (las pestañas se colocan al centro por CSS)."""
    return (f'<header class="barra-sup"><div class="marca">{_logo()}<div><b>All-In Vision</b>'
            '<small>YOLO · VISIÓN ARTIFICIAL · CEBANC</small></div></div>'
            '<div class="insignias"><span class="ins lila">+18</span><span class="ins">Sin dinero real</span>'
            '<span class="ins">Funciona sin internet</span></div></header>')


def _ilustracion():
    """Tapete ovalado con 3 fichas y el abanico J♣ Q♦ K♥ A♠ con dos cajas de detección (estilo YOLO)."""
    cartas_svg = ""
    for ang, ind, palo, color in ((-24, "J", "♣", "#204232"), (-8, "Q", "♦", "#665493"),
                                  (8, "K", "♥", "#665493"), (24, "A", "♠", "#204232")):
        cartas_svg += (f'<g transform="rotate({ang})"><rect x="-42" y="-140" width="84" height="118" rx="10" fill="#fff" stroke="#88B0A7"/>'
                       f'<text x="-33" y="-118" font-size="18" font-weight="700" fill="{color}">{ind}</text>'
                       f'<text x="-33" y="-100" font-size="16" fill="{color}">{palo}</text>'
                       f'<text x="0" y="-62" font-size="40" text-anchor="middle" fill="{color}">{palo}</text></g>')
    for ang, etiqueta, dx in ((8, "KH 0.94", -14), (24, "AS 0.97", 40)):  # caja lila + etiqueta sobre la carta detectada
        cartas_svg += (f'<g transform="rotate({ang})"><rect x="-46" y="-144" width="92" height="126" rx="6" fill="none" stroke="#9882CA" stroke-width="3"/>'
                       f'<rect x="{-46 + dx}" y="-160" width="62" height="16" rx="3" fill="#665493"/>'
                       f'<text x="{-41 + dx}" y="-148" font-size="10" font-weight="700" fill="#fff">{etiqueta}</text></g>')

    def ficha(cx, cy, r, color, trazo="#D4DED6"):
        return (f'<ellipse cx="{cx}" cy="{cy + r * .25}" rx="{r}" ry="{r * .8}" fill="#0b2a20" opacity=".5"/>'
                f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{color}"/>'
                f'<circle cx="{cx}" cy="{cy}" r="{r - 7}" fill="none" stroke="{trazo}" stroke-width="3" stroke-dasharray="9 7"/>'
                f'<circle cx="{cx}" cy="{cy}" r="{r - 20}" fill="none" stroke="{trazo}" stroke-opacity=".6" stroke-width="2"/>')
    return ('<svg class="ilustracion" viewBox="0 0 520 380" aria-hidden="true"><defs>'
            '<radialGradient id="tapete" cx="50%" cy="45%" r="60%"><stop offset="0" stop-color="#2F6B50"/><stop offset="1" stop-color="#1B3A2D"/></radialGradient>'
            '<filter id="brillo" x="-20%" y="-20%" width="140%" height="140%"><feGaussianBlur stdDeviation="5"/></filter></defs>'
            '<ellipse cx="260" cy="250" rx="240" ry="112" fill="none" stroke="#9882CA" stroke-width="6" opacity=".55" filter="url(#brillo)"/>'
            '<ellipse cx="260" cy="250" rx="240" ry="112" fill="url(#tapete)" stroke="#9882CA" stroke-width="2.5"/>'
            '<ellipse cx="260" cy="250" rx="205" ry="88" fill="none" stroke="#D4DED6" stroke-opacity=".4" stroke-dasharray="6 6"/>'
            f'<g class="cartas"><g transform="translate(270 272) scale(1.3)">{cartas_svg}</g></g>'
            + ficha(75, 290, 34, "#665493") + ficha(128, 318, 24, "#10495A") + ficha(440, 300, 32, "#88B0A7")
            + '</svg>')


def _cabecera_html():
    """Hero en dos columnas y marcador de 4 tarjetas."""
    datos = (("52", "cartas distintas"), ("15,8", "FPS en un portátil"),
             ("2.000", "partidas simuladas por jugada"), ("91", "pruebas automáticas"))
    marcador = "".join(f'<div class="dato"><b>{n}</b><span>{t}</span></div>' for n, t in datos)
    ir = "document.getElementById('zona-trabajo').scrollIntoView({behavior:'smooth'});"
    # Pulsa la pestaña Tiempo real si existe; en cualquier caso hace scroll a la zona de trabajo
    tiempo = ("[...document.querySelectorAll('button[role=tab]')].find(b=>b.textContent.includes('Tiempo'))?.click();" + ir)
    return ('<section class="hero"><div class="hero-txt"><span class="antetitulo"><i></i>YOLO26n · 52 CARTAS · TODO EN TU PORTÁTIL</span>'
            '<h1 class="titular">Tu mesa,<br>leída por <em>YOLO</em></h1>'
            '<p class="subtitulo">Haz una foto de la mesa: el modelo lee cada carta y te dice la probabilidad de ganar '
            'y la mejor jugada, en póker y en blackjack.</p>'
            '<div class="chips-movil"><span class="ins lila">+18</span><span class="ins">Sin dinero real</span>'
            '<span class="ins">Funciona sin internet</span></div>'
            f'<div class="botones"><button type="button" class="btn-ficha" onclick="{ir}">ANALIZAR UNA FOTO</button>'
            f'<button type="button" class="btn-contorno" onclick="{tiempo}">Modo tiempo real</button></div></div>'
            f'<div class="hero-arte">{_ilustracion()}</div></section>'
            f'<div class="marcador-stats">{marcador}</div>')


def visibilidad(juego):
    """Qué controles se ven según el juego: (opciones de póker, opciones de blackjack)."""
    return juego == "poker", juego == "blackjack"


PIE = ('<p class="aviso">Las cartas las detecta una IA que puede equivocarse: la recomendación es orientativa. '
       'Solo mayores de 18 · sin dinero real.</p>'
       '<p class="marca-pie">All-In Vision · YOLO · Visión Artificial · CEBANC</p>')  # el aviso es una medida del RIA (M4/M6)

ESTATICO = Path(__file__).resolve().parent / "estatico"  # logo y fuentes Montserrat locales (la demo funciona sin internet)
URL = "/gradio_api/file=" + ESTATICO.as_posix()  # así sirve Gradio 6 los ficheros permitidos con set_static_paths


def _css():
    """Diseño de Figma: fondo verde degradado, barra fija, hero, marcador, tarjetas de juego, paneles y tarjetas blancas."""
    caras = "".join(f"@font-face{{font-family:Montserrat;font-weight:{w};src:url({URL}/fuentes/Montserrat-{n}.ttf)}}"
                    for n, w in (("Light", 300), ("Regular", 400), ("Medium", 500), ("Bold", 700), ("Bold", 800)))  # sin ExtraBold: se usa Bold
    return caras + """
    /* --- Base: degradado vertical verde, texto salvia --- */
    html{background:linear-gradient(180deg,#275A43 0%,#204232 50%,#223C31 100%) no-repeat #204232 !important;min-height:100%}  /* en html: cubre todo el ancho */
    body,gradio-app,.gradio-container{background:transparent !important;color:#D4DED6;font-family:Montserrat,sans-serif}
    body{overflow-x:hidden}
    .gradio-container{max-width:1240px !important;margin-left:auto !important;margin-right:auto !important}
    .gradio-container p,.gradio-container li,.gradio-container span,.gradio-container td,h1,h2,h3,label,label span,.block-title,span[data-testid=block-info]{color:#D4DED6}
    label,label span,.block-title{font-weight:700}
    .html-container{padding:0 !important}
    .gradio-container .block,.gradio-container .form{background:transparent !important;border:0 !important;box-shadow:none}
    input,textarea,select{color:#204232 !important;background:#fff !important;border-radius:10px !important}
    input[type=radio]:checked,input[type=checkbox]:checked{background-color:#9882CA !important;border-color:#9882CA !important}
    [data-testid=block-label],label.float{background:#10495A !important;color:#D4DED6 !important;border:1px solid rgba(152,130,202,.5) !important}
    [data-testid=block-label] *{color:#D4DED6 !important}
    .image-container .wrap,.image-container .wrap *,.upload-container .wrap,.upload-container .wrap *{color:#D4DED6 !important}

    /* --- 1. Barra superior fija a todo el ancho; las pestañas se colocan encima, centradas --- */
    /* fixed y no sticky: Gradio la mete en un bloque de su misma altura y sticky se iba con el scroll, dejando las pestañas sueltas */
    .gradio-container{padding-top:64px !important}  /* hueco de la barra; en body no vale: Gradio lo pisa */
    #barra-sup{position:fixed;top:0;left:0;z-index:40;width:100vw;margin:0 !important;padding:0 !important;
      background:rgba(34,60,49,.85) !important;backdrop-filter:blur(8px);border-bottom:1px solid rgba(212,222,214,.18) !important;border-radius:0 !important}
    .barra-sup{display:flex;align-items:center;justify-content:space-between;gap:16px;height:64px;padding:0 28px}
    .marca{display:flex;align-items:center;gap:12px}
    .marca .logo{width:38px;height:38px;flex:none}
    .marca b{display:block;font-size:1.05rem;font-weight:800;color:#D4DED6;line-height:1.1}
    .marca small{display:block;font-size:.62rem;letter-spacing:.14em;color:#D0E3D0;font-weight:500}
    .insignias,.chips-movil{display:flex;gap:8px;flex-wrap:wrap}
    .ins{border:1px solid rgba(212,222,214,.45);border-radius:999px;padding:4px 12px;font-size:.72rem;font-weight:500;color:#D4DED6 !important}
    .ins.lila{background:#665493;border-color:#665493;color:#fff !important;font-weight:700}
    .chips-movil{display:none;margin-bottom:16px}
    /* Cápsula de pestañas: fija sobre el centro de la barra */
    .tab-wrapper{position:fixed !important;top:10px;left:50%;transform:translateX(-50%);z-index:60;width:auto !important;
      background:rgba(16,73,90,.55) !important;border:1px solid rgba(212,222,214,.25) !important;border-radius:999px;padding:4px !important}
    .tab-container,.tab-wrapper{border-bottom:0 !important}
    .tab-container::after,button[role=tab]::after{display:none !important}
    button[role=tab]{border-radius:999px !important;padding:7px 22px !important;font-size:.9rem;font-weight:700;
      color:#D4DED6 !important;background:transparent !important;border:0 !important;margin:0 2px;transition:background .2s,color .2s}
    button[role=tab].selected,button[role=tab][aria-selected=true]{background:#D4DED6 !important;color:#204232 !important}

    /* --- 2. Hero en dos columnas --- */
    #cabecera{background:transparent !important;padding:0 !important;overflow:visible}
    .hero{display:flex;align-items:center;justify-content:space-between;gap:32px;padding:48px 8px 24px}
    .hero-txt{flex:1 1 52%;min-width:0}
    .antetitulo{display:inline-flex;align-items:center;gap:8px;background:#10495A;border:1px solid rgba(152,130,202,.6);border-radius:999px;
      padding:6px 14px;font-size:.68rem;font-weight:700;letter-spacing:.14em;color:#D4DED6 !important;margin-bottom:20px}
    .antetitulo i{width:7px;height:7px;border-radius:50%;background:#9882CA}
    h1.titular{font-size:72px;line-height:1.02;font-weight:800;color:#D4DED6 !important;margin:0 0 18px}
    h1.titular em{font-style:normal;color:#9882CA !important}
    p.subtitulo{font-size:1.05rem;font-weight:400;line-height:1.6;color:#D4DED6 !important;margin:0 0 24px;max-width:520px}
    .botones{display:flex;flex-wrap:wrap;gap:14px}
    .botones button{font-family:inherit;cursor:pointer;border-radius:999px;padding:14px 28px;font-size:.85rem;transition:transform .2s,box-shadow .2s,background .2s}
    .btn-ficha{background:#10495A;color:#D4DED6;border:2px solid #9882CA;font-weight:800;letter-spacing:.16em;box-shadow:0 0 22px rgba(152,130,202,.45)}
    .btn-contorno{background:transparent;color:#D4DED6;border:1.5px solid rgba(212,222,214,.6);font-weight:600}
    .botones button:hover{transform:translateY(-2px);box-shadow:0 0 22px rgba(152,130,202,.5)}
    .hero-arte{flex:1 1 44%;min-width:0}
    .ilustracion{width:100%;height:auto;display:block}
    .ilustracion .cartas{animation:flotar 6s ease-in-out infinite}
    .ilustracion text{font-family:Montserrat,'Segoe UI Symbol',sans-serif}
    @keyframes flotar{0%,100%{transform:translateY(0)}50%{transform:translateY(-8px)}}

    /* --- 3. Marcador: 4 tarjetas petróleo --- */
    .marcador-stats{display:grid;grid-template-columns:repeat(4,1fr);gap:16px;margin:8px 0 8px}
    .dato{background:#10495A;border:1px solid rgba(212,222,214,.18);border-radius:16px;padding:18px 10px;text-align:center}
    .dato b{display:block;font-size:1.9rem;font-weight:800;color:#D4DED6}
    .dato span{font-size:.78rem;color:#D0E3D0;font-weight:500}

    /* --- 4. Elige tu mesa: dos tarjetas con icono, título, subtítulo y chip ELEGIDO --- */
    .seccion{font-size:.72rem;font-weight:700;letter-spacing:.2em;color:#D0E3D0;margin:28px 0 4px}
    .fichas .wrap{display:grid !important;grid-template-columns:1fr 1fr;gap:16px}
    .fichas label{position:relative;display:flex;flex-direction:row;align-items:center;gap:16px;min-height:96px;padding:16px 20px !important;
      border:1px solid rgba(212,222,214,.2) !important;border-radius:20px !important;cursor:pointer;
      background:rgba(212,222,214,.06) !important;transition:transform .2s,box-shadow .2s,border-color .2s}
    .fichas label::before{flex:none;display:grid;place-items:center;width:64px;height:64px;border-radius:16px;
      background:rgba(212,222,214,.12);font-size:2rem;color:#D4DED6}
    .fichas label:has(input[value=poker])::before{content:"♠"}
    .fichas label:has(input[value=blackjack])::before{content:"♥";color:#9882CA}
    .fichas label span{display:block;font-size:1.5rem;font-weight:800;color:#D4DED6 !important;text-align:left}
    .fichas label span::after{display:block;font-size:.78rem;font-weight:500;line-height:1.4;color:#D0E3D0;margin-top:4px}
    .fichas label:has(input[value=poker]) span::after{content:"Texas Hold'em · probabilidad de ganar, bote y pot odds"}
    .fichas label:has(input[value=blackjack]) span::after{content:"21 · estrategia básica y regla S17 del crupier"}
    .fichas label:has(input[value=blackjack]) span:first-line{color:#9882CA}
    .fichas label input{position:absolute;opacity:0;pointer-events:none}
    .fichas label:hover{transform:translateY(-2px);border-color:#9882CA !important}
    .fichas label:has(input:checked){border:2px solid #9882CA !important;background:linear-gradient(120deg,#10495A,rgba(16,73,90,.45)) !important;
      box-shadow:0 0 26px rgba(152,130,202,.45)}
    .fichas label:has(input:checked)::after{content:"ELEGIDO";position:absolute;right:20px;top:50%;transform:translateY(-50%);
      background:#665493;color:#fff;font-size:.62rem;font-weight:800;letter-spacing:.14em;padding:5px 12px;border-radius:999px}
    .fichas label:focus-within{outline:3px solid #A5A2BF;outline-offset:3px}

    /* --- 5. Zona de trabajo: paneles translúcidos --- */
    #zona-trabajo{scroll-margin-top:84px;background:transparent !important}
    .caja,.tarjeta-resultado{background:rgba(212,222,214,.07) !important;border:1px solid rgba(212,222,214,.16) !important;border-radius:20px !important;
      padding:20px !important;gap:12px !important}
    .tarjeta-resultado{padding:0 0 20px !important;overflow:hidden}
    .tarjeta-resultado>*:not(.marcador-caja){margin-left:16px;margin-right:16px;width:auto !important}
    .gradio-container .caja .titulo-panel{font-size:.7rem;font-weight:700;letter-spacing:.2em;color:#D0E3D0}
    .caja .block:has(.image-container),.caja .block:has(.upload-container){border:2px dashed rgba(212,222,214,.5) !important;border-radius:16px !important;
      background:rgba(16,73,90,.25) !important}
    .campos{gap:12px !important}
    .campos label span,.campos .block-title{font-size:.72rem;font-weight:600}
    /* Interruptor lila para "Leer en voz alta" */
    .interruptor input[type=checkbox]{appearance:none;-webkit-appearance:none;width:44px !important;height:24px !important;border-radius:999px !important;border:0 !important;
      background:radial-gradient(circle at 12px 50%,#fff 9px,transparent 10px),rgba(212,222,214,.35) !important}
    .interruptor input[type=checkbox]:checked{background:radial-gradient(circle at 32px 50%,#fff 9px,transparent 10px),#665493 !important}
    button.primary{background:#10495A !important;color:#D4DED6 !important;border:2px solid #9882CA !important;border-radius:999px !important;
      font-weight:800;letter-spacing:.2em;text-transform:uppercase;padding:18px 24px;box-shadow:0 0 22px rgba(152,130,202,.35);transition:transform .2s,box-shadow .2s}
    button.primary:hover{transform:translateY(-2px);box-shadow:0 0 28px rgba(152,130,202,.6)}
    button.secondary{background:transparent !important;color:#D4DED6 !important;border:1.5px solid rgba(212,222,214,.6) !important;border-radius:999px !important}
    button.secondary:hover{background:rgba(212,222,214,.12) !important}
    .ayuda{font-size:.75rem;color:#D0E3D0 !important;margin:0}

    /* Resultado: cabecera sobre petróleo con borde inferior lila */
    .marcador-caja,.marcador-caja .html-container{padding:0 !important;background:transparent !important;border:0 !important}
    .marcador{background:#10495A;color:#D4DED6 !important;letter-spacing:.35em;font-size:.72rem;font-weight:700;text-align:center;
      padding:14px;border-bottom:2px solid #9882CA}
    .resultado-html,.resultado-html .html-container{padding:0 !important;background:transparent !important}
    .gradio-container .tarjeta-blanca{background:#fff;border-radius:16px;padding:16px 20px;margin-top:12px;color:#204232}
    .gradio-container .tarjeta-blanca *{color:#204232}
    .tarjeta-blanca small{display:block;font-size:.66rem;font-weight:700;letter-spacing:.18em}
    .gradio-container .tarjeta-blanca small{color:#665493}
    .reco-cab{display:flex;align-items:center;justify-content:space-between;gap:12px}
    .reco{display:block;font-size:2.6rem;font-weight:800;line-height:1.1}
    .reco.larga{font-size:1.5rem}
    .gradio-container .tarjeta-blanca .pildora{background:#204232;color:#fff;border-radius:999px;padding:8px 18px;font-weight:700;font-size:.9rem;white-space:nowrap}
    .barra{height:10px;border-radius:999px;background:#D4DED6;overflow:hidden;margin:12px 0}
    .barra i{display:block;height:100%;background:#9882CA;border-radius:999px}
    .porque{font-size:.85rem;line-height:1.6;margin:0}
    .tarjeta-blanca h4{font-size:.9rem;font-weight:800;margin:0 0 10px}
    .fila{display:grid;grid-template-columns:84px 1fr 64px;gap:12px;align-items:center;font-size:.8rem;font-weight:600;padding:3px 0}
    .fila .barra{margin:0}
    .gradio-container .tarjeta-blanca .num{color:#665493;font-weight:700;text-align:right}
    ul.detalle,p.detalle{list-style:none;margin:12px 0 0;padding:0;font-size:.82rem;line-height:1.6}
    .gradio-container ul.detalle li,.gradio-container p.detalle{color:#D4DED6 !important}

    /* --- 6. Pie --- */
    #pie{background:transparent !important;text-align:center;padding:24px 0 28px}
    #pie .aviso{display:inline-block;background:rgba(102,84,147,.35);border:1px solid rgba(152,130,202,.55);border-radius:999px;
      padding:9px 20px;font-size:.78rem;color:#D4DED6 !important;margin:0 0 12px}
    #pie .marca-pie{font-size:.72rem;color:#D0E3D0 !important;margin:0}

    @media (prefers-reduced-motion:reduce){
      *,*::before,*::after{animation:none !important;transition:none !important}
      .fichas label:hover,.botones button:hover,button.primary:hover{transform:none}
    }
    @media (max-width:900px){
      .barra-sup .insignias{display:none}
      .chips-movil{display:flex}
    }
    @media (max-width:640px){
      .gradio-container{padding-left:12px !important;padding-right:12px !important;min-width:0 !important}
      .gradio-container .row,.gradio-container .column{min-width:0 !important;max-width:100% !important}
      .barra-sup{padding:0 14px;height:56px}
      .gradio-container{padding-top:92px !important}  /* barra + cápsula de pestañas */
      .marca small{display:none}
      /* Pestañas debajo del marcador, fijas bajo la barra, centradas */
      .tab-wrapper{top:62px;margin:0;width:fit-content !important;background:rgba(16,73,90,.95) !important}  /* sigue fixed y centrada; opaca para leerse sobre el contenido */
      .hero{flex-direction:column;padding:28px 0 12px;gap:8px}
      .hero-arte{display:none}
      h1.titular{font-size:clamp(2.2rem,11vw,3rem)}
      .marcador-stats{grid-template-columns:1fr 1fr;gap:10px}
      .dato b{font-size:1.5rem}
      .fichas .wrap{grid-template-columns:1fr}
      .fichas label:has(input:checked){padding-top:34px !important}
      .fichas label:has(input:checked)::after{top:10px;right:12px;transform:none}
      .botones button,button.primary,button.secondary{width:100%}
      .campos{flex-wrap:wrap}
      .fila{grid-template-columns:70px 1fr 56px}
      .reco{font-size:2rem}
    }
    """


JUEGOS = [("Póker", "poker"), ("Blackjack", "blackjack")]  # el subtítulo y el icono de cada tarjeta los pone el CSS


def construir(modelo):
    """Crea la interfaz, su tema y su css (ambos van en launch() en Gradio 6). Gradio se importa aquí para que procesar() no lo necesite."""
    import gradio as gr
    gr.set_static_paths([ESTATICO])
    lila = gr.themes.Color(c50="#f1ebf8", c100="#e3d9f1", c200="#d0c2e8", c300="#bba8dc", c400="#a995d3",
                           c500="#9882ca", c600="#7f69b0", c700="#665493", c800="#4d4070", c900="#352c4d", c950="#201a2f")
    tema = gr.themes.Base(primary_hue=lila, font=["Montserrat", "sans-serif"])

    def campos_poker():
        """Rivales, Bote y A pagar en una fila (solo con Póker)."""
        with gr.Row(visible=True, elem_classes=["campos"]) as fila:
            r = gr.Number(value=1, minimum=1, maximum=5, step=1, precision=0, label="Rivales")
            b = gr.Number(value=0, minimum=0, label="Bote")
            a = gr.Number(value=0, minimum=0, label="A pagar")
        return fila, r, b, a

    with gr.Blocks(title="All-In Vision", delete_cache=(600, 600)) as demo:  # las fotos subidas se borran a los 10 min
        gr.HTML(_barra_html(), elem_id="barra-sup")
        gr.HTML(_cabecera_html(), elem_id="cabecera")
        with gr.Tabs(elem_id="zona-trabajo"):
          with gr.Tab("Foto"):
            gr.HTML('<div class="seccion">ELIGE TU MESA</div>')
            juego = gr.Radio(JUEGOS, value="poker", show_label=False, container=False, elem_classes=["fichas"])
            with gr.Row():
                with gr.Column(elem_classes=["caja"]):
                    gr.HTML('<div class="titulo-panel">FOTO DE LA MESA</div>')
                    foto = gr.Image(sources=["upload", "webcam"], type="numpy", show_label=False, height=300)
                    gr.HTML(f'<p class="ayuda">{AYUDA}</p>')
                    g_poker, rivales, bote, a_pagar = campos_poker()
                    with gr.Column(visible=False) as g_bj:  # solo con Blackjack
                        doblado = gr.Checkbox(value=False, label="He doblado")
                    voz = gr.Checkbox(value=True, label="Leer en voz alta", elem_classes=["interruptor"])
                    boton = gr.Button("Analizar", variant="primary")
                with gr.Column(elem_classes=["tarjeta-resultado"]):
                    gr.HTML('<div class="marcador">RESULTADO</div>', elem_classes=["marcador-caja"])
                    salida = gr.Image(show_label=False, type="numpy", height=320)
                    texto = gr.HTML(elem_classes=["resultado-html"])
            frase = gr.Textbox(visible=False)
            juego.change(lambda j: [gr.update(visible=v) for v in visibilidad(j)], juego, [g_poker, g_bj], show_progress="hidden")
            boton.click(lambda i, j, r, b, a, d: procesar(i, j, r or 1, modelo, b, a, d),  # Number vacío llega como None
                        [foto, juego, rivales, bote, a_pagar, doblado],
                        [salida, texto, frase]).then(None, [frase, voz], None, js=JS_VOZ)
          with gr.Tab("Tiempo real"):
            # La cámara del navegador manda ~3 fotogramas/s; sin voz (se repetiría en cada fotograma)
            gr.HTML('<div class="seccion">ELIGE TU MESA</div>')
            juego_t = gr.Radio(JUEGOS, value="poker", show_label=False, container=False, elem_classes=["fichas"])
            with gr.Row():
                with gr.Column(elem_classes=["caja"]):
                    gr.HTML('<div class="titulo-panel">CÁMARA EN DIRECTO</div>')
                    # Cámara trasera del móvil y sin espejo (el texto de las cartas no debe invertirse)
                    cam = gr.Image(sources=["webcam"], streaming=True, type="numpy", show_label=False, height=300,
                                   webcam_options=gr.WebcamOptions(mirror=False, constraints={"video": {"facingMode": "environment"}}))
                    g_poker_t, rivales_t, bote_t, a_pagar_t = campos_poker()
                    with gr.Column(visible=False) as g_bj_t:  # solo con Blackjack
                        doblado_t = gr.Checkbox(value=False, label="He doblado")
                    reiniciar_t = gr.Button("Reiniciar (nueva mano)")
                with gr.Column(elem_classes=["tarjeta-resultado"]):
                    gr.HTML('<div class="marcador">RESULTADO</div>', elem_classes=["marcador-caja"])
                    salida_t = gr.Image(show_label=False, type="numpy", height=320)
                    texto_t = gr.HTML(elem_classes=["resultado-html"])
            juego_t.change(lambda j: [gr.update(visible=v) for v in visibilidad(j)], juego_t, [g_poker_t, g_bj_t], show_progress="hidden")
            estado = gr.State(None)  # votación y barra de ESTE usuario
            cam.stream(lambda i, j, r, b, a, s, d: transmitir(i, j, r or 1, modelo, b, a, s, d),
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
