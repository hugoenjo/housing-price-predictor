
import unittest

from housing_predictor.data import load_housing_data, split_data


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

    def test_split_dimensions(self):
        """La división debe generar los tamaños esperados."""
        X_train, X_test, y_train, y_test = split_data(self.X, self.y)

        self.assertEqual(X_train.shape, (16512, 8))
        self.assertEqual(X_test.shape, (4128, 8))
        self.assertEqual(len(y_train), 16512)
        self.assertEqual(len(y_test), 4128)

    def test_split_reproducible(self):
        """Dos divisiones con la misma configuración deben ser idénticas."""
        split_a = split_data(self.X, self.y)
        split_b = split_data(self.X, self.y)

        self.assertTrue(split_a[0].equals(split_b[0]))
        self.assertTrue(split_a[1].equals(split_b[1]))

    def test_no_overlap(self):
        """Ninguna observación debe aparecer en ambos conjuntos."""
        X_train, X_test, _, _ = split_data(self.X, self.y)

        self.assertTrue(
            set(X_train.index).isdisjoint(set(X_test.index))
        )


if __name__ == "__main__":
    unittest.main()

