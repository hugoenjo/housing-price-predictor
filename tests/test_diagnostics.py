import unittest
import numpy as np
import tempfile
from pathlib import Path

from housing_predictor.diagnostics import calculate_residuals, plot_residuals


class TestDiagnostics(unittest.TestCase):

    def test_calculate_residuals(self):
        y_true = np.array([3.0, 5.0, 7.0])
        y_pred = np.array([2.0, 5.5, 8.0])

        residuals = calculate_residuals(y_true, y_pred)

        np.testing.assert_array_almost_equal(
            residuals,
            np.array([1.0, -0.5, -1.0])
        )

    def test_residuals_mean(self):
        y_true = np.array([2.0, 4.0, 6.0])
        y_pred = np.array([1.0, 3.0, 5.0])

        residuals = calculate_residuals(y_true, y_pred)

        self.assertAlmostEqual(np.mean(residuals), 1.0)

    def test_different_lengths(self):
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.0, 2.0])

        with self.assertRaises(ValueError):
            calculate_residuals(y_true, y_pred)

    def test_empty_inputs(self):
        with self.assertRaises(ValueError):
            calculate_residuals([], [])

    def test_plot_residuals(self):
        y_true = np.array([2.0, 4.0, 6.0, 8.0])
        y_pred = np.array([1.5, 4.5, 5.5, 7.5])

        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "residuals.png"

            result = plot_residuals(
                y_true,
                y_pred,
                save_path=str(output)
            )

            self.assertTrue(result.exists())
            self.assertGreater(result.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()