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


def _caja(cx, cy, h=0.1):
    return (cx - h / 4, cy - h / 2, cx + h / 4, cy + h / 2)


class TestEsquinaContradictoria(unittest.TestCase):
    """R5: pares confirmados (KH) a distancia 0.3 con altura 0.1 -> D = 3 alturas."""
    par = [det("KH", 0.9, _caja(0.1, 0.1)), det("KH", 0.9, _caja(0.1, 0.4))]

    def test_fusiona(self):
        dets = self.par + [det("AC", 0.9, _caja(0.6, 0.2)), det("4C", 0.3, _caja(0.6, 0.5))]
        lista, avisos = cartas.limpiar(dets, esquinas=True)
        self.assertEqual(sorted(c["clase"] for c in lista), ["AC", "KH"])
        ac = next(c for c in lista if c["clase"] == "AC")
        self.assertEqual((ac["esquinas"], ac["corregida"]), (2, "4C"))
        self.assertAlmostEqual(ac["centro"][1], 0.35)
        self.assertEqual(avisos, [])

    def test_sin_esquinas_no_fusiona(self):
        dets = self.par + [det("AC", 0.9, _caja(0.6, 0.2)), det("4C", 0.3, _caja(0.6, 0.5))]
        self.assertEqual(len(cartas.limpiar(dets, esquinas=False)[0]), 3)

    def test_ambas_claras_no_fusiona(self):
        dets = self.par + [det("AC", 0.9, _caja(0.6, 0.2)), det("4C", 0.8, _caja(0.6, 0.5))]
        self.assertEqual(len(cartas.limpiar(dets, esquinas=True)[0]), 3)

    def test_distancia_no_encaja(self):
        dets = self.par + [det("AC", 0.9, _caja(0.6, 0.2)), det("4C", 0.3, _caja(0.6, 0.8))]
        self.assertEqual(len(cartas.limpiar(dets, esquinas=True)[0]), 3)

    def test_sin_par_confirmado(self):
        dets = [det("AC", 0.9, _caja(0.6, 0.2)), det("4C", 0.3, _caja(0.6, 0.5))]
        self.assertEqual(len(cartas.limpiar(dets, esquinas=True)[0]), 2)


class TestVotacion(unittest.TestCase):
    def carta(self, clase="AH"):
        return {"clase": clase, "conf": 0.9, "centro": (0.5, 0.5)}

    def pasar(self, v, pasos):
        """Envía una lista de (cartas, avisos) y devuelve la salida del último fotograma."""
        for c, a in pasos:
            salida = v.actualizar(c, a)
        return salida

    def test_carta_en_un_fotograma_no_es_estable(self):
        """Una carta que sale en 1 de 5 fotogramas no se considera estable."""
        pasos = [([self.carta()], [])] + [([], [])] * 4
        self.assertEqual(self.pasar(cartas.Votacion(5, 3), pasos)[0], [])

    def test_carta_en_tres_fotogramas_es_estable(self):
        """Una carta que sale en 3 de 5 fotogramas sí es estable."""
        pasos = [([self.carta()], []), ([], []), ([self.carta()], []), ([], []), ([self.carta()], [])]
        estables, _ = self.pasar(cartas.Votacion(5, 3), pasos)
        self.assertEqual([c["clase"] for c in estables], ["AH"])

    def test_aviso_en_un_fotograma_se_ignora(self):
        """Un aviso en un solo fotograma no llega a la salida."""
        pasos = [([], ["aviso"])] + [([], [])] * 4
        self.assertEqual(self.pasar(cartas.Votacion(5, 3), pasos)[1], [])

    def test_aviso_en_tres_fotogramas_se_mantiene(self):
        """Un aviso en 3 de 5 fotogramas se mantiene (con el texto del más reciente)."""
        pasos = [([], ["viejo"]), ([], []), ([], ["medio"]), ([], []), ([], ["nuevo"])]
        self.assertEqual(self.pasar(cartas.Votacion(5, 3), pasos)[1], ["nuevo"])

    def test_sin_votacion_n1_k1(self):
        """Con n=1 y k=1 devuelve lo mismo que recibe."""
        c = [self.carta("AH"), self.carta("2C")]
        self.assertEqual(cartas.Votacion(1, 1).actualizar(c, ["x"]), (c, ["x"]))

    def test_k_mayor_que_n(self):
        """Con k > n (o k < 1) lanza ValueError."""
        for n, k in ((3, 4), (3, 0)):
            with self.assertRaises(ValueError):
                cartas.Votacion(n, k)


if __name__ == "__main__":
    unittest.main()
