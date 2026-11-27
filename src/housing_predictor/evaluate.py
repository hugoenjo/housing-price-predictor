 
import numpy as np


def evaluate_model(y_true, y_pred):
    """Calculate regression evaluation metrics."""

    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)

    if len(y_true) == 0:
        raise ValueError("Inputs must not be empty.")

    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")

    mse = np.mean((y_true - y_pred) ** 2)
    mae = np.mean(np.abs(y_true - y_pred))

    total_variance = np.sum((y_true - np.mean(y_true)) ** 2)
    residual_variance = np.sum((y_true - y_pred) ** 2)

    # R2 is undefined when all actual values are identical.
    if np.isclose(total_variance, 0.0):
        r2 = float("nan")
    else:
        r2 = 1 - residual_variance / total_variance

    return {
        "MSE": mse,
        "MAE": mae,
        "R2": r2
    }
