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
    def test_procesar_blackjack(self):
        modelo = ModeloFalso()
        entrada = np.zeros((480, 640, 3), np.uint8)
        img, md, frase = app.procesar(entrada, "blackjack", 1, modelo)
        self.assertEqual(img.shape, (720, 1280, 3))
        self.assertEqual(img[100, 100].tolist(), [0, 0, 255])  # BGR azul -> RGB: azul al final
        self.assertIn("**jugada: pedir**", md)
        self.assertIn("Pide", frase)
        self.assertIn("¿Por qué?", md)
        self.assertEqual(modelo.ultimo["imgsz"], 960)

    def test_procesar_poker_tabla_de_jugadas(self):
        """Póker en el flop: el markdown trae la tabla de probabilidades de jugadas."""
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
        self.assertIn("**Probabilidad de cada jugada al river**", md)
        self.assertIn("| Jugada | Probabilidad |", md)
        self.assertIn("| color |", md)

    def test_sin_imagen(self):
        img, md, frase = app.procesar(None, "poker", 1, ModeloFalso())
        self.assertIsNone(img)
        self.assertIn("Sube", md)
        self.assertEqual(frase, "")


if __name__ == "__main__":
    unittest.main()
