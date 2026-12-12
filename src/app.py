"""App web (Gradio) para la demo en directo: foto de la mesa -> YOLO -> reglas -> recomendación.

Uso (dentro del contenedor):
    python src/app.py            # y abrir http://127.0.0.1:7860
"""
import argparse

import numpy as np

import cartas
import predecir

PESOS = "/proyecto/models/runs/mejora1_escala/weights/best.pt"
AYUDA = ("Abajo de la foto, las cartas del jugador; arriba, la mesa (póker) o el crupier (blackjack). "
         "La voz la genera tu navegador: no se envía nada a servicios externos.")


def procesar(imagen_rgb, juego, rivales, modelo):
    """Devuelve (imagen_rgb_anotada, markdown, frase). Sin gradio, para poder probarla."""
    if imagen_rgb is None:
        return None, "Sube o haz una foto de la mesa primero.", ""
    bgr = np.ascontiguousarray(imagen_rgb[:, :, ::-1])  # Gradio da RGB; YOLO y cv2 usan BGR
    resultado = modelo.predict(source=bgr, imgsz=960, device="cpu", verbose=False)[0]
    # Una foto suelta: sin votación, semilla fija y 2000 simulaciones
    datos = predecir.analizar_datos(cartas.desde_yolo(resultado), juego, max(1, min(5, int(rivales))), 2000,  # acotado: la API de Gradio acepta cualquier número
                                    semilla=0, votacion=None)
    anotada = np.ascontiguousarray(resultado.plot())
    objetivo = datos["prob"] if datos["prob"] is not None else datos["riesgo"]
    predecir.dibujar_marcador(anotada, datos, objetivo)
    lineas = [f"**{l}**" if l.startswith(("recomendación", "jugada")) else l for l in datos["lineas"]]
    return anotada[:, :, ::-1], "\n".join(f"- {l}" for l in lineas), datos["frase"]


# Habla en el navegador (SpeechSynthesis): recibe [frase, casilla]
JS_VOZ = """(frase, voz) => {
    window.speechSynthesis.cancel();
    if (voz && frase) {
        const u = new SpeechSynthesisUtterance(frase);
        u.lang = "es-ES";
        window.speechSynthesis.speak(u);
    }
}"""


def construir(modelo):
    """Crea la interfaz y su tema (el tema va en launch() en Gradio 6). Gradio se importa aquí para que procesar() no lo necesite."""
    import gradio as gr
    tema = gr.themes.Base(primary_hue=gr.themes.Color(
        c50="#f1ebf8", c100="#e3d9f1", c200="#d0c2e8", c300="#bba8dc", c400="#a995d3",
        c500="#9882ca", c600="#7f69b0", c700="#665493", c800="#4d4070", c900="#352c4d", c950="#201a2f"))
    with gr.Blocks(title="All-In Vision") as demo:
        gr.Markdown("# All-In Vision\n### YOLO · Visión Artificial · CEBANC\n" + AYUDA)
        with gr.Row():
            with gr.Column():
                foto = gr.Image(sources=["upload", "webcam"], type="numpy", label="Foto de la mesa")
                juego = gr.Radio([("Póker", "poker"), ("Blackjack", "blackjack")],
                                 value="poker", label="Juego")
                rivales = gr.Slider(1, 5, value=1, step=1, label="Rivales (solo póker)")
                voz = gr.Checkbox(value=True, label="Leer en voz alta")
                boton = gr.Button("Analizar", variant="primary")
            with gr.Column():
                salida = gr.Image(label="Resultado", type="numpy")
                texto = gr.Markdown()
        frase = gr.Textbox(visible=False)
        boton.click(lambda i, j, r: procesar(i, j, r, modelo), [foto, juego, rivales],
                    [salida, texto, frase]).then(None, [frase, voz], None, js=JS_VOZ)
    return demo, tema


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pesos", default=PESOS)
    ap.add_argument("--puerto", type=int, default=7860)
    args = ap.parse_args()
    from ultralytics import YOLO  # el modelo se carga una sola vez, al arrancar
    # 0.0.0.0 hace falta dentro del contenedor; quién entra lo decide el puerto publicado en compose
    demo, tema = construir(YOLO(args.pesos))
    demo.launch(server_name="0.0.0.0", server_port=args.puerto, theme=tema,
                max_file_size="10mb")  # una foto de móvil ocupa menos; evita que una subida enorme tumbe la demo


if __name__ == "__main__":
    main()
