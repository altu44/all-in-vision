import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
try:
    import cv2  # noqa: F401  (dibujar_marcador lo necesita)
    import numpy as np
    import app
except ImportError:  # en Windows no hay cv2 ni numpy: se saltan estas pruebas
    cv2 = None


class _Num(list):
    """Imita el tensor de ultralytics: solo se usa .tolist()."""
    def tolist(self):
        return list(self)


class ResultadoFalso:
    """Lo mínimo que usa cartas.desde_yolo, más plot() (devuelve BGR)."""
    names = {0: "10H", 1: "6C", 2: "KD"}

    def __init__(self):
        caja = lambda x, y: [x - .02, y - .02, x + .02, y + .02]
        self.boxes = type("B", (), {
            "xyxyn": _Num([caja(.3, .8), caja(.6, .8), caja(.5, .2)]),
            "conf": _Num([.9, .9, .9]), "cls": _Num([0, 1, 2])})()

    def plot(self):
        img = np.zeros((720, 1280, 3), np.uint8)
        img[:, :, 0] = 255  # azul en BGR
        return img


class ModeloFalso:
    def predict(self, **kw):
        self.ultimo = kw
        return [ResultadoFalso()]


@unittest.skipUnless(cv2, "falta cv2")
class TestApp(unittest.TestCase):
    def test_visibilidad(self):
        """Póker enseña sus opciones y oculta las de blackjack, y al revés."""
        self.assertEqual(app.visibilidad("poker"), (True, False))
        self.assertEqual(app.visibilidad("blackjack"), (False, True))

    def test_procesar_blackjack(self):
        modelo = ModeloFalso()
        entrada = np.zeros((480, 640, 3), np.uint8)
        img, md, frase = app.procesar(entrada, "blackjack", 1, modelo)
        self.assertEqual(img.shape, (720, 1280, 3))
        self.assertEqual(img[100, 100].tolist(), [0, 0, 255])  # BGR azul -> RGB: azul al final
        self.assertIn('<b class="reco">Pedir</b>', md)  # acción en la tarjeta blanca
        self.assertIn("Pide", frase)
        self.assertIn("¿Por qué?", md)
        self.assertEqual(modelo.ultimo["imgsz"], 960)

    def test_procesar_blackjack_doblado(self):
        """Con "He doblado" no hay jugada recomendada y se avisa de esperar al crupier."""
        _, md, frase = app.procesar(np.zeros((480, 640, 3), np.uint8), "blackjack", 1, ModeloFalso(), doblado=True)
        self.assertNotIn("jugada:", md)
        self.assertNotIn("RECOMENDACIÓN</small><b class=\"reco\">Pedir", md)  # sin acción recomendada
        self.assertIn("espera al crupier", frase)

    def test_procesar_poker_tabla_de_jugadas(self):
        """Póker en el flop: el HTML trae la tarjeta con las probabilidades de jugadas."""
        class Flop(ResultadoFalso):
            names = {0: "AH", 1: "KH", 2: "2H", 3: "7H", 4: "9C"}

            def __init__(self):
                caja = lambda x, y: [x - .02, y - .02, x + .02, y + .02]
                self.boxes = type("B", (), {
                    "xyxyn": _Num([caja(.3, .8), caja(.6, .8), caja(.2, .2), caja(.4, .2), caja(.6, .2)]),
                    "conf": _Num([.9] * 5), "cls": _Num(range(5))})()

        class Modelo:
            def predict(self, **kw):
                return [Flop()]

        _, md, _ = app.procesar(np.zeros((480, 640, 3), np.uint8), "poker", 1, Modelo())
        self.assertIn("Probabilidad de cada jugada al river", md)
        self.assertIn("<span>color</span>", md)
        self.assertIn("de ganar</span>", md)  # píldora con la probabilidad de ganar

    def test_transmitir_vota_y_reinicia(self):
        """Tiempo real: la carta solo cuenta tras 3 fotogramas; reiniciar vacía el estado."""
        modelo, entrada, estado = ModeloFalso(), np.zeros((480, 640, 3), np.uint8), None
        for _ in range(2):
            _, md, estado = app.transmitir(entrada, "blackjack", 1, modelo, 0, 0, estado)
            self.assertIn("jugador: - | crupier: -", md)  # aún sin cartas estables
        img, md, estado = app.transmitir(entrada, "blackjack", 1, modelo, 0, 0, estado)
        self.assertIn("jugador: 10H 6C | crupier: KD", md)
        self.assertEqual(img.shape, (720, 1280, 3))
        self.assertIsNotNone(estado["valor"])
        img, md, estado = app.reiniciar()
        self.assertIsNone(estado)
        _, md, estado = app.transmitir(entrada, "blackjack", 1, modelo, 0, 0, estado)
        self.assertIn("jugador: - | crupier: -", md)  # vuelve a empezar la votación
        self.assertIsNone(app.transmitir(None, "poker", 1, modelo, 0, 0, estado)[0])

    def test_html_escapa_texto(self):
        """Los textos del análisis se escapan: una clase con HTML no puede inyectar etiquetas."""
        datos = {"lineas": ["<script>x</script>"], "estado": "esperando", "prob": None, "riesgo": None,
                 "accion": None, "frase": "", "porque": [], "jugadas": []}
        out = app._resultado_html(datos)
        self.assertNotIn("<script>", out)
        self.assertIn("&lt;script&gt;", out)

    def test_sin_imagen(self):
        img, md, frase = app.procesar(None, "poker", 1, ModeloFalso())
        self.assertIsNone(img)
        self.assertIn("Sube", md)
        self.assertEqual(frase, "")

    def test_rechaza_imagen_enorme_o_sin_color(self):
        # La imagen llega de la red: más de 10000 px por lado o sin 3 canales se rechaza antes de procesarla
        with self.assertRaises(ValueError):
            app.procesar(np.zeros((10001, 10, 3), np.uint8), "poker", 1, ModeloFalso())
        app.procesar(np.zeros((4032, 10, 3), np.uint8), "poker", 1, ModeloFalso())  # foto de móvil de 12 MP: se acepta
        with self.assertRaises(ValueError):
            app.procesar(np.zeros((100, 100), np.uint8), "poker", 1, ModeloFalso())

    def test_certificado_con_ips(self):
        import os
        import tempfile
        from cryptography import x509
        with tempfile.TemporaryDirectory() as d:
            cert, clave = app.crear_certificado(d, ["10.1.2.3"])
            c = x509.load_pem_x509_certificate(Path(cert).read_bytes())
            san = c.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
            ips = [str(i) for i in san.get_values_for_type(x509.IPAddress)]
            self.assertEqual(ips, ["127.0.0.1", "10.1.2.3"])
            self.assertEqual(san.get_values_for_type(x509.DNSName), ["localhost"])
            if os.name == "posix":
                self.assertEqual(os.stat(clave).st_mode & 0o777, 0o600)


if __name__ == "__main__":
    unittest.main()
