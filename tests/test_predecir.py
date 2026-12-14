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
