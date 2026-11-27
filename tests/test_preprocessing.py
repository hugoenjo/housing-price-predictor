import unittest
import numpy as np

from housing_predictor.preprocessing import StandardScaler


class TestStandardScaler(unittest.TestCase):

    def setUp(self):
        self.X = np.array([
            [10.0, 100.0],
            [20.0, 200.0],
            [30.0, 300.0],
            [40.0, 400.0]
        ])

        self.scaler = StandardScaler()

    def test_initialization(self):
        """The scaler should initialize without fitted parameters."""
        self.assertIsNone(self.scaler.mean)
        self.assertIsNone(self.scaler.std)
        self.assertIsNone(self.scaler.n_features)

    def test_fit(self):
        """The scaler should calculate the correct statistics."""
        self.scaler.fit(self.X)

        np.testing.assert_allclose(
            self.scaler.mean,
            np.array([25.0, 250.0])
        )

        np.testing.assert_allclose(
            self.scaler.std,
            np.array([np.std(self.X[:, 0]), np.std(self.X[:, 1])])
        )

        self.assertEqual(self.scaler.n_features, 2)

    def test_transform(self):
        """Transformed features should have mean zero and std one."""
        X_scaled = self.scaler.fit_transform(self.X)

        np.testing.assert_allclose(
            np.mean(X_scaled, axis=0),
            np.zeros(2),
            atol=1e-10
        )

        np.testing.assert_allclose(
            np.std(X_scaled, axis=0),
            np.ones(2),
            atol=1e-10
        )

    def test_fit_transform(self):
        """fit_transform should return the same result as separate calls."""
        result_a = StandardScaler().fit_transform(self.X)

        scaler = StandardScaler()
        scaler.fit(self.X)
        result_b = scaler.transform(self.X)

        np.testing.assert_allclose(result_a, result_b)

    def test_transform_before_fit(self):
        """Transforming before fitting should raise an error."""
        with self.assertRaises(ValueError):
            self.scaler.transform(self.X)

    def test_wrong_number_of_features(self):
        """Transforming with a different number of features should fail."""
        self.scaler.fit(self.X)

        with self.assertRaises(ValueError):
            self.scaler.transform(np.array([[1.0, 2.0, 3.0]]))

    def test_constant_feature(self):
        """Constant features should not cause division by zero."""
        X = np.array([
            [5.0, 10.0],
            [5.0, 20.0],
            [5.0, 30.0]
        ])

        X_scaled = StandardScaler().fit_transform(X)

        self.assertTrue(np.all(np.isfinite(X_scaled)))
        np.testing.assert_array_equal(
            X_scaled[:, 0],
            np.zeros(3)
        )


if __name__ == "__main__":
    unittest.main()
