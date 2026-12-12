import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import predecir
from test_predecir import det

try:
    import cv2  # noqa: F401
    import numpy as np
except ImportError:  # en Windows no hay cv2 ni numpy: se saltan las pruebas del marcador
    cv2 = None

POKER = [det("AH", 0.8, x=0.3), det("AS", 0.8, x=0.6),
         det("2C", 0.2, x=0.2), det("7D", 0.2, x=0.4), det("KH", 0.2, x=0.6)]


class TestAnalizarDatos(unittest.TestCase):
    def test_poker(self):
        d = predecir.analizar_datos(POKER, "poker", simulaciones=200, semilla=1)
        self.assertEqual(d["estado"], "ok")
        self.assertTrue(0 <= d["prob"] <= 1)
        self.assertIn("por ciento", d["frase"])

    def test_blackjack(self):
        d = predecir.analizar_datos([det("10H", 0.8, x=0.3), det("4C", 0.8, x=0.6), det("5D", 0.2)],
                                    "blackjack")
        self.assertEqual(d["frase"], "Sumas 14 contra un 5. Plántate.")
        self.assertEqual(d["riesgo"], 6 / 13)

    def test_aviso_y_esperando(self):
        d = predecir.analizar_datos([det("AH", 0.8, x=i / 10) for i in range(3)], "poker")
        self.assertEqual(d["estado"], "aviso")
        self.assertIn("Vuelve a enfocar", d["frase"])
        self.assertEqual(predecir.analizar_datos([], "poker")["estado"], "esperando")


@unittest.skipUnless(cv2, "falta cv2")
class TestMarcador(unittest.TestCase):
    def test_tres_estados(self):
        casos = [({"estado": "ok", "prob": 0.67, "riesgo": None, "accion": "igualar", "frase": ""}, 0.67),
                 ({"estado": "ok", "prob": None, "riesgo": 0.3, "accion": "pedir", "frase": ""}, 0.3),
                 ({"estado": "aviso", "prob": None, "riesgo": None, "accion": None, "frase": ""}, None),
                 ({"estado": "esperando", "prob": None, "riesgo": None, "accion": None,
                   "frase": "Esperando cartas."}, None)]
        for datos, valor in casos:
            img = np.zeros((720, 1280, 3), np.uint8)
            predecir.dibujar_marcador(img, datos, valor)
            self.assertEqual(img.shape, (720, 1280, 3))
            self.assertTrue(img[600:].any(), datos["estado"])   # cambia la parte de abajo
            self.assertFalse(img[:500].any())                    # y no la de arriba


if __name__ == "__main__":
    unittest.main()
