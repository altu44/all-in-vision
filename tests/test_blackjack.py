import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import blackjack as bj


class TestBlackjack(unittest.TestCase):
    def test_valor(self):
        """El As cuenta 11 si no se pasa; devuelve (total, blanda)."""
        self.assertEqual(bj.valor(["AH", "6C"]), (17, True))
        self.assertEqual(bj.valor(["AH", "AC", "9D"]), (21, True))
        self.assertEqual(bj.valor(["KH", "6C", "AD"]), (17, False))

    def test_mano_pasada(self):
        """Una mano de más de 21 lanza ValueError."""
        with self.assertRaises(ValueError):
            bj.estrategia(["KH", "QC", "5D"], 5)

    def test_duras(self):
        """Estrategia con manos duras: pedir, plantarse y doblar (solo con 2 cartas)."""
        self.assertEqual(bj.estrategia(["10H", "6C"], 10), "pedir")
        self.assertEqual(bj.estrategia(["10H", "2C"], 4), "plantarse")
        self.assertEqual(bj.estrategia(["7H", "4C"], 6), "doblar")
        self.assertEqual(bj.estrategia(["7H", "4C"], 11), "pedir")
        self.assertEqual(bj.estrategia(["3H", "3C", "5D"], 6), "pedir")  # 11 con 3 cartas: no se dobla

    def test_parejas(self):
        """Estrategia con parejas: separar, plantarse o tratar como dura."""
        self.assertEqual(bj.estrategia(["8H", "8C"], 10), "separar")
        self.assertEqual(bj.estrategia(["10H", "KC"], 6), "plantarse")
        self.assertEqual(bj.estrategia(["9H", "9C"], 7), "plantarse")
        self.assertEqual(bj.estrategia(["5H", "5C"], 6), "doblar")

    def test_blandas(self):
        """Estrategia con manos blandas (con As)."""
        self.assertEqual(bj.estrategia(["AH", "7C"], 9), "pedir")
        self.assertEqual(bj.estrategia(["AH", "7C"], 2), "plantarse")
        self.assertEqual(bj.estrategia(["AH", "7C"], 5), "doblar")
        self.assertEqual(bj.estrategia(["AH", "3C", "4D"], 5), "plantarse")

    def test_hilo(self):
        """El contador Hi-Lo suma, resta y calcula la cuenta real; nuevo_mazo la reinicia."""
        c = bj.ContadorHiLo(barajas=6)
        c.registrar(["2H", "5C", "KD", "AS", "7S", "3D"])
        self.assertEqual(c.corriente, 1)
        self.assertAlmostEqual(c.real, 1 / (6 - 6 / 52))
        c.nuevo_mazo()
        self.assertEqual(c.corriente, 0)


class TestEsBlackjack(unittest.TestCase):
    def test_valores(self):
        self.assertTrue(bj.es_blackjack(["AD", "KC"]))
        self.assertFalse(bj.es_blackjack(["AD", "5C", "5H"]))  # 21 con 3 cartas
        self.assertFalse(bj.es_blackjack(["10H", "JC"]))       # 20


class TestResolver(unittest.TestCase):
    def test_resultados(self):
        r = lambda m, c, **kw: bj.resolver(m, c, **kw)[0]
        j19 = ["7H", "AC", "2C", "9H"]
        self.assertEqual(r(j19, ["8C", "7D", "10D"]), "gana")        # captura: crupier 25
        self.assertEqual(r(j19, ["10C", "7D"]), "gana")              # 19 contra 17
        self.assertEqual(r(["10H", "7C"], ["10C", "7D"]), "empate")
        self.assertEqual(r(j19, ["10C", "5D"]), "crupier_pide")      # 15 < 17
        self.assertEqual(r(["AH", "6C"], ["AC", "6D"]), "empate")    # 17 blando: se planta
        self.assertEqual(r(["10H", "6C", "9D"], ["10C", "5D", "KD"]), "pierde")  # los dos se pasan
        self.assertEqual(bj.resolver(["AD", "KC"], ["10C", "7D"]), ("gana", "blackjack natural: se paga 3 a 2"))
        self.assertEqual(r(["AD", "KC"], ["10C", "7D"], separada=True), "gana")  # 21 contra 17, normal
        self.assertEqual(r(["10H", "QC"], ["AS", "KD"]), "pierde")   # blackjack del crupier
        self.assertEqual(r(["AD", "KC"], ["AS", "KD"]), "empate")


class TestProbPasarse(unittest.TestCase):
    def test_valores(self):
        self.assertEqual(bj.prob_pasarse(["10H", "2C"]), 4 / 13)   # duro 12: 10, J, Q, K
        self.assertEqual(bj.prob_pasarse(["10H", "AC"]), 0)         # 21 blando: con As=1 no pasa
        self.assertEqual(bj.prob_pasarse(["10H", "6C", "5D"]), 1)   # 21 duro: cualquier carta pasa
        self.assertEqual(bj.prob_pasarse(["6H", "5C"]), 0)          # 11
        self.assertEqual(bj.prob_pasarse(["AH", "6C"]), 0)          # blando 17


if __name__ == "__main__":
    unittest.main()
