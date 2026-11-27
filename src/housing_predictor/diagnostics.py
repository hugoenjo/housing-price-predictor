
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def calculate_residuals(y_true, y_pred):
    """Calculate prediction residuals: actual values minus predictions."""

    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)

    if len(y_true) == 0:
        raise ValueError("The input arrays must not be empty.")

    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")

    return y_true - y_pred


def plot_residuals(y_true, y_pred, save_path="results/figures/residual_analysis.png"):
    """Plot residuals against predictions and show their distribution."""

    residuals = calculate_residuals(y_true, y_pred)
    predictions = np.asarray(y_pred, dtype=float).reshape(-1)

    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Residuals versus predicted values.
    axes[0].scatter(predictions, residuals, alpha=0.35)
    axes[0].axhline(y=0, linestyle="--")
    axes[0].set_title("Residuals vs Predicted Values")
    axes[0].set_xlabel("Predicted values")
    axes[0].set_ylabel("Residuals")

    # Distribution of residuals.
    axes[1].hist(residuals, bins=40, edgecolor="black")
    axes[1].axvline(x=0, linestyle="--")
    axes[1].set_title("Distribution of Residuals")
    axes[1].set_xlabel("Residual")
    axes[1].set_ylabel("Frequency")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    return output_path
