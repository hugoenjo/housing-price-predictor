import unittest
import numpy as np

from housing_predictor.evaluate import evaluate_model


class TestEvaluateModel(unittest.TestCase):

    def test_perfect_predictions(self):
        """Perfect predictions should produce zero error and R2 = 1."""
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.0, 2.0, 3.0])

        metrics = evaluate_model(y_true, y_pred)

        self.assertAlmostEqual(metrics["MSE"], 0.0)
        self.assertAlmostEqual(metrics["MAE"], 0.0)
        self.assertAlmostEqual(metrics["R2"], 1.0)

    def test_known_errors(self):
        """Metrics should match their expected values."""
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([2.0, 2.0, 5.0])

        metrics = evaluate_model(y_true, y_pred)

        self.assertAlmostEqual(metrics["MSE"], 5 / 3)
        self.assertAlmostEqual(metrics["MAE"], 1.0)
        self.assertAlmostEqual(metrics["R2"], -1.5)

    def test_different_lengths(self):
        """Inputs with different lengths should raise an error."""
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.0, 2.0])

        with self.assertRaises(ValueError):
            evaluate_model(y_true, y_pred)


if __name__ == "__main__":
    unittest.main()
