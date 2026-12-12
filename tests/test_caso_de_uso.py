import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import caso_de_uso

A = (0.1, 0.1, 0.2, 0.2)
B = (0.5, 0.5, 0.6, 0.6)
C = (0.7, 0.1, 0.8, 0.2)


def real(clase, caja):
    return {"clase": clase, "caja": caja}


def det(clase, conf, caja):
    return {"clase": clase, "conf": conf, "caja": caja}


class TestCasoDeUso(unittest.TestCase):
    def test_foto_perfecta(self):
        """Todas las cartas detectadas y sin avisos: correcta con y sin reglas."""
        r = caso_de_uso.evaluar_foto([real("AH", A), real("KS", B)],
                                     [det("AH", 0.9, A), det("KS", 0.8, B)])
        self.assertTrue(r["correcta_sin_reglas"])
        self.assertEqual(r["resultado_con_reglas"], "correcta")

    def test_carta_que_falta(self):
        """Si falta una carta, sin reglas es incorrecta y con reglas es error silencioso."""
        r = caso_de_uso.evaluar_foto([real("AH", A), real("KS", B)], [det("AH", 0.9, A)])
        self.assertFalse(r["correcta_sin_reglas"])
        self.assertEqual(r["resultado_con_reglas"], "error_silencioso")

    def test_ah_y_ad_solapadas(self):
        """AH y AD en la misma esquina: sin reglas incorrecta; con reglas la app se abstiene."""
        r = caso_de_uso.evaluar_foto([real("AH", A)], [det("AH", 0.9, A), det("AD", 0.6, A)])
        self.assertFalse(r["correcta_sin_reglas"])
        self.assertEqual(r["resultado_con_reglas"], "abstencion")
        self.assertEqual(r["clase_equivocada_misma_esquina"], 1)

    def test_seis_detectado_como_nueve(self):
        """Un 6 real detectado como 9 en la misma esquina cuenta como confusión 6<->9."""
        r = caso_de_uso.evaluar_foto([real("6H", A)], [det("9H", 0.9, A)])
        self.assertEqual(r["confusiones_69"], 1)
        self.assertEqual(r["clase_equivocada_misma_esquina"], 1)
        self.assertFalse(r["correcta_sin_reglas"])

    def test_conf_bajo_minimo_se_ignora(self):
        """Una detección con conf < conf_min no cuenta (ni como carta ni como confusión)."""
        r = caso_de_uso.evaluar_foto([real("AH", A)],
                                     [det("AH", 0.9, A), det("9H", 0.1, C), det("KS", 0.2, B)])
        self.assertTrue(r["correcta_sin_reglas"])
        self.assertEqual(r["resultado_con_reglas"], "correcta")

    def test_resumen(self):
        """El resumen cuenta fotos correctas, abstenciones y errores."""
        buena = caso_de_uso.evaluar_foto([real("AH", A)], [det("AH", 0.9, A)])
        mala = caso_de_uso.evaluar_foto([real("AH", A)], [])
        r = caso_de_uso.resumir([buena, mala])
        self.assertEqual((r["correctas_sin"], r["errores_con"], r["abstenciones_con"]), (1, 1, 0))

    def test_barrido_umbrales(self):
        """Errores silenciosos esperados por umbral (aquí suben al faltar cartas) y porcentajes que cuadran."""
        # foto 1: AH segura + KS dudosa (0,3) -> con umbral bajo es correcta, con alto falta KS
        # foto 2: solo una detección dudosa de AH (0,2) -> con umbral >0,2 no se ve nada
        datos = [([real("AH", A), real("KS", B)], [det("AH", 0.9, A), det("KS", 0.3, B)]),
                 ([real("AH", A)], [det("AH", 0.2, A)])]
        filas = caso_de_uso.barrido(datos, [0.1, 0.25, 0.5])
        self.assertEqual([f["pct_errores_silenciosos"] for f in filas], [0.0, 50.0, 100.0])
        for f in filas:
            self.assertEqual(f["correctas_con"] + f["abstenciones_con"] + f["errores_con"], f["fotos"])
            self.assertAlmostEqual(f["pct_responde"] + f["pct_abstenciones"], 100.0)

    def test_barrido_sin_respuestas(self):
        """Si ninguna foto responde, el acierto si responde queda vacío."""
        datos = [([real("AH", A)], [det("AH", 0.9, A), det("AD", 0.8, A)])]  # siempre aviso
        f = caso_de_uso.barrido(datos, [0.5])[0]
        self.assertEqual((f["pct_responde"], f["pct_acierto_si_responde"]), (0.0, ""))


if __name__ == "__main__":
    unittest.main()
