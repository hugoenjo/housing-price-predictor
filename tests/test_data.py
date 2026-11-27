
import unittest

from housing_predictor.data import load_housing_data


class TestDatos(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Cargar los datos una sola vez para todas las pruebas
        cls.X, cls.y = load_housing_data()

    def test_dimensiones(self):
        """X debe tener 20.640 filas y 8 columnas."""
        self.assertEqual(self.X.shape, (20640, 8))

    def test_objetivo(self):
        """y debe tener 20.640 elementos."""
        self.assertEqual(len(self.y), 20640)

    def test_datos_validos(self):
        """Ni X ni y deben contener valores ausentes (NaN)."""
        self.assertFalse(self.X.isna().any().any())
        self.assertFalse(self.y.isna().any())


if __name__ == "__main__":
    unittest.main()
