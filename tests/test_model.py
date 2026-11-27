import unittest
import numpy as np

from housing_predictor.model import LinearRegression, RidgeRegression


class TestLinearRegression(unittest.TestCase):

    def setUp(self):
        self.model = LinearRegression(
            learning_rate=0.05,
            n_iterations=2000
        )

        self.X = np.array([
            [1.0],
            [2.0],
            [3.0],
            [4.0]
        ])

        self.y = np.array([3.0, 5.0, 7.0, 9.0])

    def test_initialization(self):
        """The model should initialize its parameters correctly."""
        self.assertEqual(self.model.learning_rate, 0.05)
        self.assertEqual(self.model.n_iterations, 2000)
        self.assertIsNone(self.model.weights)
        self.assertIsNone(self.model.bias)
        self.assertEqual(self.model.loss_history, [])

    def test_forward(self):
        """The forward pass should calculate predictions correctly."""
        self.model.weights = np.array([2.0])
        self.model.bias = 1.0

        predictions = self.model._forward(self.X)

        np.testing.assert_array_equal(
            predictions,
            np.array([3.0, 5.0, 7.0, 9.0])
        )

    def test_compute_loss(self):
        """The MSE should be calculated correctly."""
        y_true = np.array([3.0, 5.0, 7.0])
        y_pred = np.array([2.0, 5.0, 9.0])

        loss = self.model._compute_loss(y_true, y_pred)

        self.assertAlmostEqual(loss, 5 / 3)

    def test_compute_gradients(self):
        """The gradients should have the correct values."""
        X = np.array([[1.0], [2.0]])
        y_true = np.array([2.0, 4.0])
        y_pred = np.array([1.0, 2.0])

        dw, db = self.model._compute_gradients(
            X, y_true, y_pred
        )

        self.assertAlmostEqual(dw[0], -5.0)
        self.assertAlmostEqual(db, -3.0)

    def test_update_parameters(self):
        """Gradient descent should update weights and bias."""
        self.model.weights = np.array([1.0])
        self.model.bias = 1.0

        self.model._update_parameters(
            np.array([2.0]),
            4.0
        )

        self.assertAlmostEqual(self.model.weights[0], 0.9)
        self.assertAlmostEqual(self.model.bias, 0.8)

    def test_fit(self):
        """The model should learn a simple linear relationship."""
        self.model.fit(self.X, self.y)

        self.assertEqual(len(self.model.loss_history), 2000)
        self.assertLess(
            self.model.loss_history[-1],
            self.model.loss_history[0]
        )

        self.assertAlmostEqual(self.model.weights[0], 2.0, places=2)
        self.assertAlmostEqual(self.model.bias, 1.0, places=2)

    def test_predict(self):
        """Predictions should match the learned linear relationship."""
        self.model.fit(self.X, self.y)

        predictions = self.model.predict(
            np.array([[5.0], [6.0]])
        )

        np.testing.assert_allclose(
            predictions,
            np.array([11.0, 13.0]),
            atol=0.01
        )

    def test_predict_before_training(self):
        """Prediction before training should raise an error."""
        with self.assertRaises(ValueError):
            self.model.predict(self.X)

    def test_predict_wrong_features(self):
        """Prediction with the wrong number of features should fail."""
        self.model.fit(self.X, self.y)

        with self.assertRaises(ValueError):
            self.model.predict(
                np.array([[1.0, 2.0]])
            )


class TestRidgeRegression(unittest.TestCase):

    def setUp(self):
        self.model = RidgeRegression(
            learning_rate=0.05,
            n_iterations=2000,
            alpha=0.1
        )

        self.X = np.array([
            [1.0],
            [2.0],
            [3.0],
            [4.0]
        ])

        self.y = np.array([3.0, 5.0, 7.0, 9.0])

    def test_initialization(self):
        """Ridge should initialize its parameters and regularization strength."""
        self.assertEqual(self.model.alpha, 0.1)
        self.assertEqual(self.model.learning_rate, 0.05)
        self.assertEqual(self.model.n_iterations, 2000)
        self.assertIsNone(self.model.weights)
        self.assertIsNone(self.model.bias)

    def test_negative_alpha(self):
        """A negative regularization strength should be rejected."""
        with self.assertRaises(ValueError):
            RidgeRegression(alpha=-0.1)

    def test_regularization_penalty(self):
        """The loss should include alpha multiplied by the squared weights."""
        self.model.weights = np.array([2.0])
        self.model.bias = 1.0

        y_true = np.array([3.0, 5.0])
        y_pred = np.array([3.0, 5.0])

        loss = self.model._compute_loss(y_true, y_pred)

        self.assertAlmostEqual(loss, 0.4)

    def test_regularized_gradients(self):
        """The weight gradient should include the L2 derivative."""
        self.model.weights = np.array([1.0])
        self.model.bias = 0.0

        X = np.array([[1.0], [2.0]])
        y_true = np.array([2.0, 4.0])
        y_pred = np.array([1.0, 2.0])

        dw, db = self.model._compute_gradients(
            X, y_true, y_pred
        )

        self.assertAlmostEqual(dw[0], -4.8)
        self.assertAlmostEqual(db, -3.0)

    def test_fit(self):
        """Ridge should train and keep its parameters finite."""
        self.model.fit(self.X, self.y)

        self.assertEqual(len(self.model.loss_history), 2000)
        self.assertLess(
            self.model.loss_history[-1],
            self.model.loss_history[0]
        )

        self.assertTrue(np.all(np.isfinite(self.model.weights)))
        self.assertTrue(np.isfinite(self.model.bias))

    def test_zero_alpha_matches_linear_regression(self):
        """With alpha zero, Ridge should match ordinary linear regression."""
        ridge = RidgeRegression(
            learning_rate=0.05,
            n_iterations=2000,
            alpha=0.0
        )

        linear = LinearRegression(
            learning_rate=0.05,
            n_iterations=2000
        )

        ridge.fit(self.X, self.y)
        linear.fit(self.X, self.y)

        np.testing.assert_allclose(
            ridge.weights,
            linear.weights,
            atol=1e-10
        )

        self.assertAlmostEqual(
            ridge.bias,
            linear.bias,
            places=10
        )


if __name__ == "__main__":
    unittest.main()
