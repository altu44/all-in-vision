import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import poker


class TestPoker(unittest.TestCase):
    def test_orden_de_categorias(self):
        """Las 9 categorías de mano salen ordenadas de carta alta a escalera de color."""
        manos = [
            ["2H", "5C", "7D", "9S", "KH"],    # carta alta
            ["2H", "2C", "7D", "9S", "KH"],    # pareja
            ["2H", "2C", "7D", "7S", "KH"],    # doble pareja
            ["2H", "2C", "2D", "9S", "KH"],    # trío
            ["5H", "6C", "7D", "8S", "9H"],    # escalera
            ["2H", "5H", "7H", "9H", "KH"],    # color
            ["2H", "2C", "2D", "9S", "9H"],    # full
            ["2H", "2C", "2D", "2S", "KH"],    # póker
            ["5H", "6H", "7H", "8H", "9H"],    # escalera de color
        ]
        evals = [poker.evaluar(m) for m in manos]
        self.assertEqual([e[0] for e in evals], list(range(9)))
        self.assertEqual(evals, sorted(evals))
        self.assertEqual(len(poker.NOMBRES), 9)

    def test_escalera_a5_menor_que_2_6(self):
        """La escalera A-2-3-4-5 vale menos que la 2-3-4-5-6."""
        a5 = poker.evaluar(["AH", "2C", "3D", "4S", "5H"])
        s6 = poker.evaluar(["2H", "3C", "4D", "5S", "6H"])
        self.assertEqual(a5[0], 4)
        self.assertLess(a5, s6)

    def test_kicker(self):
        """A igualdad de pareja gana el mejor kicker."""
        self.assertGreater(poker.evaluar(["AH", "AC", "KD", "5S", "2H"]),
                           poker.evaluar(["AD", "AS", "QD", "5C", "2D"]))

    def test_mejor_de_siete(self):
        """Con 7 cartas elige la mejor mano de 5 (escalera real)."""
        self.assertEqual(poker.evaluar(["AH", "KH", "QH", "JH", "10H", "2C", "2D"])[0], 8)

    def test_fase(self):
        """La fase se deduce de las cartas en mesa y 2 cartas no es válido."""
        self.assertEqual([poker.fase([0] * n) for n in (0, 3, 4, 5)], ["preflop", "flop", "turn", "river"])
        with self.assertRaises(ValueError):
            poker.fase([0, 0])

    def test_ases_preflop(self):
        """Dos ases preflop contra 1 rival ganan alrededor del 85 %."""
        p = poker.probabilidad_ganar(["AH", "AS"], [], rivales=1, simulaciones=5000, semilla=1)
        self.assertAlmostEqual(p, 0.85, delta=0.03)

    def test_escalera_real_es_1(self):
        """Con escalera real hecha la probabilidad es 1."""
        p = poker.probabilidad_ganar(["AH", "KH"], ["QH", "JH", "10H"], simulaciones=200, semilla=1)
        self.assertEqual(p, 1.0)

    def test_validaciones(self):
        """Rechaza cartas repetidas, mesa inválida y 0 rivales."""
        with self.assertRaises(ValueError):
            poker.probabilidad_ganar(["AH", "AH"], [])
        with self.assertRaises(ValueError):
            poker.probabilidad_ganar(["AH", "KH"], ["AH", "2C", "3D"])
        with self.assertRaises(ValueError):
            poker.probabilidad_ganar(["AH", "KH"], ["2C", "3D"])
        with self.assertRaises(ValueError):
            poker.probabilidad_ganar(["AH", "KH"], [], rivales=0)

    def test_recomendar(self):
        """La recomendación sigue el reparto justo y los pot odds."""
        # 1 rival: justo = 50 %
        self.assertEqual(poker.recomendar(0.8, 1)[0], "subir")
        self.assertEqual(poker.recomendar(0.5, 1)[0], "pasar")
        # a pagar 50 con bote 50: pot odds = 50 %
        self.assertEqual(poker.recomendar(0.4, 1, bote=50, a_pagar=50)[0], "retirarse")
        self.assertEqual(poker.recomendar(0.6, 1, bote=50, a_pagar=50)[0], "igualar")
        self.assertEqual(poker.recomendar(0.8, 1, bote=50, a_pagar=50)[0], "subir")

    def test_outs_proyecto_de_color(self):
        """Color a una carta + sobrecartas: 9 corazones y 3 A + 3 K dan 15 outs."""
        self.assertEqual(len(poker.outs(["AH", "KH"], ["2H", "7H", "9C"])), 15)

    def test_outs_excluye_mejora_de_la_mesa(self):
        """Emparejar la mesa mejora a todos: 7 y 2 no cuentan, pero un As sí (pareja de ases)."""
        o = poker.outs(["AH", "KD"], ["7C", "7D", "2S"])
        self.assertNotIn("7H", o)
        self.assertNotIn("7S", o)
        self.assertNotIn("2C", o)
        self.assertIn("AS", o)

    def test_outs_solo_flop_y_turn(self):
        """Sin mesa o con river no hay outs."""
        self.assertEqual(poker.outs(["AH", "KH"], []), {})
        self.assertEqual(poker.outs(["AH", "KH"], ["2H", "7H", "9C", "3D", "4S"]), {})

    def test_prob_ligar(self):
        """9 outs: ~35 % con dos cartas por salir y 9/46 con una."""
        self.assertAlmostEqual(poker.prob_ligar(9, ["2H", "7H", "9C"]), 0.35, places=2)
        self.assertEqual(poker.prob_ligar(9, ["2H", "7H", "9C", "3D"]), 9 / 46)

    def test_prob_jugadas_suma_uno(self):
        """En flop (exacto), turn y preflop (Monte Carlo) las 9 probabilidades suman 1."""
        for mesa in (["2H", "7H", "9C"], ["2H", "7H", "9C", "3D"], []):
            p = poker.prob_jugadas(["AH", "KH"], mesa, simulaciones=200)
            self.assertEqual(len(p), 9)
            self.assertAlmostEqual(sum(p), 1)

    def test_prob_jugadas_river(self):
        """En el river solo queda la categoría actual (pareja de ases)."""
        p = poker.prob_jugadas(["AH", "AD"], ["2H", "7C", "9C", "3D", "KS"])
        self.assertEqual(p[1], 1)

    def test_prob_jugadas_trio_en_flop(self):
        """Con trío en el flop no se baja de trío y sí puede salir full o póker."""
        p = poker.prob_jugadas(["7H", "7D"], ["7C", "2S", "9D"])
        self.assertEqual(p[0] + p[1], 0)
        self.assertGreater(p[6], 0)
        self.assertGreater(p[7], 0)

    def test_prob_jugadas_proyecto_de_color(self):
        """Turn con 4 corazones: los 9 corazones restantes dan color (>= 9/46)."""
        p = poker.prob_jugadas(["AH", "KH"], ["2H", "7H", "9C", "3D"])
        self.assertGreaterEqual(p[5] + p[8], 9 / 46 - 1e-12)

    def test_prob_jugadas_valida(self):
        with self.assertRaises(ValueError):
            poker.prob_jugadas(["AH"], [])
        with self.assertRaises(ValueError):
            poker.prob_jugadas(["AH", "KH"], ["2H", "7H"])


if __name__ == "__main__":
    unittest.main()
