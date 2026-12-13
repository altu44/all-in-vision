import sys
import tempfile
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import preparar_mejora2 as pm

CLASES = Path(__file__).resolve().parents[1] / "configs" / "data.yaml"


def hacer_export(raiz, nombres_clases, fotos):
    """fotos: {nombre.jpg: texto de etiqueta o None (sin archivo)}; todo en train."""
    (raiz / "train" / "images").mkdir(parents=True)
    (raiz / "train" / "labels").mkdir()
    (raiz / "data.yaml").write_text("names: " + str(nombres_clases) + "\n", encoding="utf-8")
    for nombre, txt in fotos.items():
        (raiz / "train" / "images" / nombre).write_bytes(b"x")
        if txt is not None:
            (raiz / "train" / "labels" / (Path(nombre).stem + ".txt")).write_text(txt, encoding="utf-8")


class TestPrepararMejora2(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.t = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        for s in ("train", "valid"):
            (self.t / "cartas" / s / "images").mkdir(parents=True)
        self.export = self.t / "export"

    def correr(self, repetir=5):
        return pm.preparar(self.export, self.t / "cartas", CLASES, self.t / "out", repetir)

    def test_descarta_reservadas_y_sin_sesion(self):
        hacer_export(self.export, ["AH", "10C"], {
            "s04_001_jpg.rf.a.jpg": "0 0.5 0.5 0.1 0.1\n", "s01_002_jpg.rf.b.jpg": "",
            "sinsesion.jpg": "", "s05_001_jpg.rf.c.jpg": "1 0.5 0.5 0.1 0.1\n"})
        r = self.correr()
        self.assertEqual(r["fotos_por_sesion"], {5: 1})
        self.assertEqual(len(r["descartadas"]), 3)

    def test_reasigna_ids_por_nombre(self):
        # En el export AH=0 y 10C=1; en configs/data.yaml 10C=0 y AH=38
        hacer_export(self.export, ["AH", "10C"], {"s05_001.jpg": "0 0.5 0.5 0.1 0.1\n1 0.2 0.2 0.1 0.1\n"})
        self.correr(repetir=1)
        lab = (self.t / "out" / "reales" / "labels" / "s05_001_r0.txt").read_text().split("\n")
        self.assertEqual(lab[0].split()[0], "38")
        self.assertEqual(lab[1].split()[0], "0")

    def test_clase_desconocida(self):
        hacer_export(self.export, ["XX"], {"s05_001.jpg": ""})
        with self.assertRaisesRegex(ValueError, "XX"):
            self.correr()

    def test_repetir_y_yaml(self):
        hacer_export(self.export, ["AH"], {"s05_001.jpg": None})   # sin etiqueta = sin cartas
        r = self.correr(repetir=3)
        self.assertEqual(len(list((self.t / "out" / "reales" / "images").iterdir())), 3)
        self.assertEqual(r["fotos_sin_cartas"], 1)
        txt = r["yaml"].read_text()
        self.assertIn("cartas/train/images", txt)
        self.assertIn("out/reales/images", txt)
        self.assertIn("nc: 52", txt)
        self.assertEqual(pm.leer_nombres(r["yaml"])[0], "10C")

    def test_names_sin_sangria(self):
        """Formato real de Roboflow: lista sin sangría y otra clave detrás."""
        f = self.t / "roboflow.yaml"
        f.write_text("train: ../train/images\nnames:\n- 10C\n- AH\nnc: 2\nroboflow:\n  version: 4\n", encoding="utf-8")
        self.assertEqual(pm.leer_nombres(f), {0: "10C", 1: "AH"})

    def test_sin_fotos_nuevas(self):
        hacer_export(self.export, ["AH"], {"s03_001.jpg": ""})
        with self.assertRaisesRegex(ValueError, "ninguna foto"):
            self.correr()

    def test_linea_mala(self):
        hacer_export(self.export, ["AH"], {"s05_001.jpg": "0 0.5 1.5 0.1 0.1\n"})
        with self.assertRaisesRegex(ValueError, "s05_001.txt línea 1"):
            self.correr()


if __name__ == "__main__":
    unittest.main()
