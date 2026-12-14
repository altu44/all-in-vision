import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import cartas
import predecir


def det(clase, y, conf=0.9, x=0.5):
    """Detección falsa: caja pequeña con centro (x, y)."""
    return {"clase": clase, "conf": conf, "caja": (x - 0.02, y - 0.02, x + 0.02, y + 0.02)}


class TestPredecir(unittest.TestCase):
    def texto(self, dets, juego, **kw):
        return "\n".join(predecir.analizar(dets, juego, simulaciones=200, semilla=1, **kw))

    def test_blackjack_dos_manos_separadas(self):
        """Captura real: QC+9C a la izquierda y QS+5C a la derecha, crupier 6C: dos manos por separado."""
        dets = [det("QC", 0.8, x=0.15), det("9C", 0.8, x=0.25), det("QS", 0.8, x=0.65),
                det("5C", 0.8, x=0.75), det("6C", 0.2)]
        d = predecir.analizar_datos(dets, "blackjack")
        self.assertIn("mano 1: QC 9C → 19, plantarse", d["lineas"])
        self.assertIn("mano 2: QS 5C → 15, plantarse", d["lineas"])  # 15 dura contra 6: plantarse
        self.assertEqual((d["estado"], d["accion"]), ("ok", "plantarse"))
        self.assertEqual(len(d["porque"]), 2)

    def test_blackjack_una_mano_sin_cambios(self):
        """Una sola mano (aunque abierta, con un hueco > 0,25 y 1 carta por grupo): salida de siempre."""
        d = predecir.analizar_datos([det("10H", 0.8, x=0.3), det("6C", 0.8, x=0.7), det("KD", 0.2)], "blackjack")
        self.assertEqual(d["lineas"][1:], ["jugador suma 16, crupier 10", "jugada: pedir"])

    def test_blackjack_doblado(self):
        """Doblado: sin acción ni riesgo; con 3 cartas en varias manos solo esa queda sin recomendación."""
        una = [det("5H", 0.8, x=0.4), det("6C", 0.8, x=0.5), det("KD", 0.8, x=0.6), det("6S", 0.2)]
        d = predecir.analizar_datos(una, "blackjack", doblado=True)
        self.assertEqual((d["estado"], d["accion"], d["riesgo"]), ("ok", None, None))
        self.assertIn("has doblado: espera al crupier", d["lineas"])
        dos = una[:3] + [det("2D", 0.8, x=0.9), det("9H", 0.8, x=0.95), det("6S", 0.2)]
        dos[0], dos[1], dos[2] = det("5H", 0.8, x=0.05), det("6C", 0.8, x=0.1), det("KD", 0.8, x=0.15)
        d = predecir.analizar_datos(dos, "blackjack", doblado=True)
        t = "\n".join(d["lineas"])
        self.assertIn("mano 1: 5H 6C KD → 21, has doblado", t)
        self.assertIn("mano 2: 2D 9H → 11, doblar", t)

    def test_blackjack_natural(self):
        """AD + KC contra 6C: blackjack, sin acción ni riesgo; contra un 10 avisa del posible empate."""
        d = predecir.analizar_datos([det("AD", 0.8, x=0.4), det("KC", 0.8, x=0.6), det("6C", 0.2)], "blackjack")
        self.assertIn("jugada: ¡blackjack! (paga 3 a 2)", d["lineas"])
        self.assertIn("¡Blackjack! Ganas 3 a 2", d["frase"])
        self.assertEqual((d["estado"], d["accion"], d["riesgo"]), ("ok", None, None))
        self.assertNotIn("empate", "\n".join(d["porque"]))
        d = predecir.analizar_datos([det("AD", 0.8, x=0.4), det("KC", 0.8, x=0.6), det("QH", 0.2)], "blackjack")
        self.assertIn("empate", "\n".join(d["porque"]))

    def test_blackjack_separado_no_es_natural(self):
        """A + K en una mano tras separar cuenta como 21, no como blackjack."""
        dets = [det("AD", 0.8, x=0.15), det("KC", 0.8, x=0.25), det("QS", 0.8, x=0.65),
                det("5C", 0.8, x=0.75), det("6C", 0.2)]
        t = "\n".join(predecir.analizar_datos(dets, "blackjack")["lineas"])
        self.assertIn("mano 1: AD KC → 21", t)
        self.assertNotIn("blackjack", t.lower())

    def test_blackjack_resolucion(self):
        """Captura real: 7H AC 2C 9H (19) contra crupier 8C 7D 10D (25): el crupier se pasa y ganas."""
        jug = [det("7H", 0.8, x=0.3), det("AC", 0.8, x=0.4), det("2C", 0.8, x=0.5), det("9H", 0.8, x=0.6)]
        d = predecir.analizar_datos(jug + [det("8C", 0.2, x=0.3), det("7D", 0.2, x=0.5), det("10D", 0.2, x=0.7)],
                                    "blackjack")
        self.assertIn("crupier: 8C 7D 10D → 25, se pasa", d["lineas"])
        self.assertIn("resultado: ¡ganas! (19 contra 25: el crupier se pasa)", d["lineas"])
        self.assertEqual(d["frase"], "Ganas: 19 contra 25, el crupier se pasa.")
        self.assertEqual((d["estado"], d["accion"], d["riesgo"]), ("ok", None, None))
        # Crupier con 15: debe pedir; doblado: se paga el doble
        d = predecir.analizar_datos(jug + [det("10D", 0.2, x=0.4), det("5D", 0.2, x=0.6)], "blackjack", doblado=True)
        self.assertIn("resultado: el crupier tiene 15: debe pedir otra carta", d["lineas"])
        d = predecir.analizar_datos(jug + [det("10D", 0.2, x=0.4), det("7D", 0.2, x=0.6)], "blackjack", doblado=True)
        self.assertIn("el doble", d["lineas"][-1])
        # Con 0 cartas del crupier sigue esperando
        d = predecir.analizar_datos(jug, "blackjack")
        self.assertEqual(d["lineas"][-1], "esperando 1 carta del crupier (hay 0)")

    def test_agrupar_manos_umbral(self):
        c = lambda x: {"clase": "2C", "centro": (x, 0.8)}
        self.assertEqual([len(m) for m in cartas.agrupar_manos([c(.1), c(.2), c(.6), c(.7)])], [2, 2])
        self.assertEqual(len(cartas.agrupar_manos([c(.1), c(.2), c(.6), c(.7)], hueco=0.5)), 1)
        self.assertEqual(len(cartas.agrupar_manos([c(.1), c(.6), c(.7)])), 1)  # grupo de 1: no se separa
        self.assertEqual(cartas.agrupar_manos([]), [])

    def test_poker_flop(self):
        """Póker: 2 cartas abajo y 3 arriba dan fase flop y una recomendación."""
        dets = [det("AH", 0.8, x=0.3), det("AS", 0.8, x=0.6),
                det("2C", 0.2, x=0.2), det("7D", 0.2, x=0.4), det("KH", 0.2, x=0.6)]
        t = self.texto(dets, "poker")
        self.assertIn("fase: flop", t)
        self.assertIn("recomendación:", t)

    def test_porque_poker_flop(self):
        """Póker con apuesta: la explicación trae pot odds y outs."""
        dets = [det("AH", 0.8, x=0.3), det("KH", 0.8, x=0.6),
                det("2H", 0.2, x=0.2), det("7H", 0.2, x=0.4), det("9C", 0.2, x=0.6)]
        d = predecir.analizar_datos(dets, "poker", simulaciones=200, semilla=1, bote=50, a_pagar=25)
        t = "\n".join(d["porque"])
        self.assertIn("Pot odds", t)
        self.assertIn("Outs", t)
        self.assertNotIn("Pot odds", "\n".join(d["lineas"]))  # el vídeo no cambia

    def test_jugadas_poker_flop(self):
        """Póker ok: "jugadas" suma 1, de mayor a menor categoría, y no toca "lineas"."""
        dets = [det("AH", 0.8, x=0.3), det("KH", 0.8, x=0.6),
                det("2H", 0.2, x=0.2), det("7H", 0.2, x=0.4), det("9C", 0.2, x=0.6)]
        d = predecir.analizar_datos(dets, "poker", simulaciones=200, semilla=1)
        self.assertAlmostEqual(sum(p for _, p in d["jugadas"]), 1)
        self.assertEqual(d["jugadas"][0][0], "color")
        self.assertEqual(predecir.analizar_datos([], "poker")["jugadas"], [])

    def test_porque_blackjack(self):
        """Blackjack: la explicación habla del riesgo de pasarse."""
        d = predecir.analizar_datos([det("10H", 0.8, x=0.3), det("6C", 0.8, x=0.6), det("KD", 0.2)],
                                    "blackjack", simulaciones=200, semilla=1)
        self.assertIn("te pasas", "\n".join(d["porque"]))

    def test_blackjack(self):
        """Blackjack: 2 cartas abajo y 1 arriba dan una jugada."""
        t = self.texto([det("10H", 0.8, x=0.3), det("6C", 0.8, x=0.6), det("KD", 0.2)], "blackjack")
        self.assertIn("jugada: pedir", t)

    def test_blackjack_pasada(self):
        """Blackjack: una mano de más de 21 se indica en vez de fallar."""
        dets = [det("10H", 0.8, x=0.2), det("KC", 0.8, x=0.5), det("5S", 0.8, x=0.8), det("4D", 0.2)]
        self.assertIn("mano pasada", self.texto(dets, "blackjack"))

    def test_aviso_vuelve_a_enfocar(self):
        """Una carta repetida con 3 cajas da aviso y no se calcula la recomendación."""
        dets = [det("AH", 0.8, x=i / 10) for i in range(3)]
        t = self.texto(dets, "poker")
        self.assertIn("vuelve a enfocar", t)
        self.assertNotIn("recomendación", t)

    def test_seis_dudoso(self):
        """Un 6 con confianza baja dispara el aviso 6/9."""
        t = self.texto([det("6H", 0.8, conf=0.4, x=0.3), det("2C", 0.8, x=0.6)], "poker")
        self.assertIn("6/9 dudoso", t)
        self.assertIn("vuelve a enfocar", t)

    def test_votacion_ignora_aviso_suelto(self):
        """Con Votacion(5,3), un aviso R1 en un solo fotograma no da "vuelve a enfocar" y la recomendación sigue."""
        buenos = [det("AH", 0.8, x=0.3), det("AS", 0.8, x=0.6),
                  det("2C", 0.2, x=0.2), det("7D", 0.2, x=0.4), det("KH", 0.2, x=0.6)]
        # AD con el mismo hueco que AH pero menos confianza: dispara R1
        con_aviso = buenos + [det("AD", 0.8, conf=0.7, x=0.3)]
        v = cartas.Votacion(5, 3)
        for dets in [buenos] * 3:  # calentamiento: las cartas tardan k fotogramas en ser estables
            self.texto(dets, "poker", votacion=v)
        for dets in [con_aviso, buenos]:
            t = self.texto(dets, "poker", votacion=v)
            self.assertNotIn("vuelve a enfocar", t)
            self.assertIn("recomendación:", t)
        self.assertIn("vuelve a enfocar", self.texto(con_aviso, "poker"))  # sin votación sí salta

    def test_falta_algo(self):
        """Con una sola carta del jugador dice qué falta."""
        self.assertIn("esperando 2 cartas", self.texto([det("AH", 0.8)], "poker"))


if __name__ == "__main__":
    unittest.main()
