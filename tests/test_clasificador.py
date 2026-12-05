import csv
import os
import tempfile
import unittest

import numpy as np
from keras.models import load_model

import clasificador


class TestClasificadorLimones(unittest.TestCase):
    """Pruebas unitarias para la lógica de etiquetas, control y modelo."""

    def test_cargar_etiquetas_formato_teachable_machine(self):
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tmp:
            tmp.write("0 Dañado\n1 Verde\n2 Maduro\n3 nulo\n\n10 Extra\n")
            ruta = tmp.name

        try:
            etiquetas = clasificador.ClasificadorApp._cargar_etiquetas(ruta)
            self.assertEqual(etiquetas, ["Dañado", "Verde", "Maduro", "nulo", "Extra"])
        finally:
            os.remove(ruta)

    def test_evaluar_clase_mapeo_comandos(self):
        app_dummy = clasificador.ClasificadorApp.__new__(clasificador.ClasificadorApp)

        self.assertEqual(app_dummy._evaluar_clase("Maduro"), (b"2", "Maduro"))
        self.assertEqual(app_dummy._evaluar_clase("Dañado"), (b"1", "Dañado"))
        self.assertEqual(app_dummy._evaluar_clase("podrido"), (b"1", "Dañado"))
        self.assertEqual(app_dummy._evaluar_clase("Verde"), (None, "Verde"))
        self.assertEqual(app_dummy._evaluar_clase("nulo"), (None, ""))

    def test_registro_csv_en_directorio_temporal(self):
        app_dummy = clasificador.ClasificadorApp.__new__(clasificador.ClasificadorApp)
        app_dummy.contadores = {"Maduro": 2, "Dañado": 1, "Verde": 3, "Total": 6}

        with tempfile.TemporaryDirectory() as tmp_dir:
            original_dir = clasificador.REGISTROS_DIR
            try:
                clasificador.REGISTROS_DIR = tmp_dir
                app_dummy.preparar_base_datos()
                app_dummy.registrar_evento("Clasificado: Maduro")

                with open(app_dummy.csv_file, "r", encoding="utf-8") as f:
                    filas = list(csv.reader(f))

                self.assertEqual(len(filas), 2)
                self.assertEqual(filas[0], ["Fecha", "Hora", "Evento", "Maduros", "Dañados", "Verdes", "Total"])
                self.assertEqual(filas[1][2:], ["Clasificado: Maduro", "2", "1", "3", "6"])
            finally:
                clasificador.REGISTROS_DIR = original_dir

    def test_modelo_y_etiquetas_activos(self):
        self.assertTrue(os.path.exists(clasificador.MODEL_PATH))
        self.assertTrue(os.path.exists(clasificador.LABELS_PATH))

        etiquetas = clasificador.ClasificadorApp._cargar_etiquetas(clasificador.LABELS_PATH)
        modelo = load_model(clasificador.MODEL_PATH, compile=False)

        entrada = np.zeros((1, 224, 224, 3), dtype=np.float32)
        salida = modelo(entrada, training=False).numpy()

        self.assertEqual(salida.shape, (1, len(etiquetas)))
        self.assertAlmostEqual(float(np.sum(salida[0])), 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
