
import unittest
import numpy as np

from housing_predictor.evaluate import evaluate_model


class TestEvaluateModel(unittest.TestCase):

    def test_perfect_predictions(self):
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.0, 2.0, 3.0])
        metrics = evaluate_model(y_true, y_pred)

        self.assertAlmostEqual(metrics["MSE"], 0.0)
        self.assertAlmostEqual(metrics["MAE"], 0.0)
        self.assertAlmostEqual(metrics["R2"], 1.0)

    def test_known_errors(self):
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([2.0, 2.0, 5.0])
        metrics = evaluate_model(y_true, y_pred)

        self.assertAlmostEqual(metrics["MSE"], 5 / 3)
        self.assertAlmostEqual(metrics["MAE"], 1.0)
        self.assertAlmostEqual(metrics["R2"], -1.5)

    def test_different_lengths(self):
        with self.assertRaises(ValueError):
            evaluate_model([1.0, 2.0], [1.0])

    def test_empty_inputs(self):
        with self.assertRaises(ValueError):
            evaluate_model([], [])

    def test_constant_target(self):
        metrics = evaluate_model(
            [5.0, 5.0, 5.0],
            [4.0, 5.0, 6.0]
        )

        self.assertTrue(np.isnan(metrics["R2"]))
        self.assertAlmostEqual(metrics["MSE"], 2 / 3)
        self.assertAlmostEqual(metrics["MAE"], 2 / 3)

