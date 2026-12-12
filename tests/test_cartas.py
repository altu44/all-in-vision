import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import cartas


def det(clase, conf, caja):
    return {"clase": clase, "conf": conf, "caja": caja}


class TestCartas(unittest.TestCase):
    def test_solapadas_de_clase_distinta(self):
        """R1: de dos cajas solapadas con clase distinta se queda la de mayor confianza y se avisa."""
        dets = [det("AD", 0.6, (0.1, 0.1, 0.2, 0.2)), det("AH", 0.9, (0.1, 0.1, 0.21, 0.2))]
        lista, avisos = cartas.limpiar(dets)
        self.assertEqual([c["clase"] for c in lista], ["AH"])
        self.assertEqual(len(avisos), 1)
        self.assertIn("AD", avisos[0])

    def test_dos_esquinas_misma_carta(self):
        """R2: dos cajas de la misma clase son una sola carta con 2 esquinas y centro medio."""
        dets = [det("AH", 0.9, (0.1, 0.1, 0.2, 0.2)), det("AH", 0.8, (0.6, 0.6, 0.7, 0.7))]
        lista, avisos = cartas.limpiar(dets)
        self.assertEqual(len(lista), 1)
        self.assertEqual(lista[0]["esquinas"], 2)
        self.assertEqual(lista[0]["conf"], 0.9)
        self.assertAlmostEqual(lista[0]["centro"][0], 0.4)
        self.assertEqual(avisos, [])

    def test_tres_cajas_avisa(self):
        """R3: más de 2 esquinas de una misma carta genera un aviso."""
        dets = [det("AH", 0.9, (i / 10, 0, i / 10 + 0.05, 0.05)) for i in range(3)]
        lista, avisos = cartas.limpiar(dets)
        self.assertEqual(len(lista), 1)
        self.assertTrue(any("más esquinas de AH" in a for a in avisos))

    def test_conf_min(self):
        """Las detecciones por debajo de la confianza mínima se descartan."""
        lista, _ = cartas.limpiar([det("AH", 0.1, (0, 0, 0.1, 0.1))])
        self.assertEqual(lista, [])

    def test_seis_nueve_dudoso(self):
        """R4: un 6 o 9 con conf < 0.6 avisa (y se mantiene); con conf alta o otro rango no."""
        lista, avisos = cartas.limpiar([det("6H", 0.4, (0, 0, 0.1, 0.1))])
        self.assertEqual(len(lista), 1)
        self.assertIn("6/9 dudoso: 6H", avisos[0])
        self.assertEqual(cartas.limpiar([det("9S", 0.9, (0, 0, 0.1, 0.1))])[1], [])
        self.assertEqual(cartas.limpiar([det("7S", 0.4, (0, 0, 0.1, 0.1))])[1], [])

    def test_separar_por_zona(self):
        """Separa las cartas de abajo (jugador) y de arriba (mesa/crupier) según la y del centro."""
        c = [{"clase": "AH", "centro": (0.5, 0.8)}, {"clase": "2C", "centro": (0.5, 0.2)}]
        abajo, arriba = cartas.separar_por_zona(c)
        self.assertEqual([x["clase"] for x in abajo], ["AH"])
        self.assertEqual([x["clase"] for x in arriba], ["2C"])

    def test_quitar_ya_vistas(self):
        """Quita las cartas ya vistas (no se repiten con una baraja) y avisa."""
        c = [{"clase": "AH"}, {"clase": "2C"}]
        nuevas, avisos = cartas.quitar_ya_vistas(c, {"AH"})
        self.assertEqual([x["clase"] for x in nuevas], ["2C"])
        self.assertEqual(len(avisos), 1)

    def test_rango_y_palo(self):
        """Separa rango y palo y rechaza clases que no existen."""
        self.assertEqual(cartas.rango_y_palo("10H"), ("10", "H"))
        for mala in ("1H", "AX", "", "ZZ"):
            with self.assertRaises(ValueError):
                cartas.rango_y_palo(mala)

    def test_desde_yolo(self):
        """Convierte un Results falso de ultralytics en la lista de detecciones."""
        r = SimpleNamespace(
            names={0: "AH", 1: "10S"},
            boxes=SimpleNamespace(
                xyxyn=SimpleNamespace(tolist=lambda: [[0.1, 0.2, 0.3, 0.4], [0.5, 0.5, 0.6, 0.6]]),
                conf=SimpleNamespace(tolist=lambda: [0.9, 0.7]),
                cls=SimpleNamespace(tolist=lambda: [0.0, 1.0]),
            ),
        )
        d = cartas.desde_yolo(r)
        self.assertEqual(d[1]["clase"], "10S")
        self.assertEqual(d[0]["caja"], (0.1, 0.2, 0.3, 0.4))


if __name__ == "__main__":
    unittest.main()
