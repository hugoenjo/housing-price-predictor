import numpy as np

from housing_predictor.train import train_model


def evaluate_model(y_true, y_pred):
    """Calculate regression evaluation metrics."""

    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)

    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")

    mse = np.mean((y_true - y_pred) ** 2)
    mae = np.mean(np.abs(y_true - y_pred))

    total_variance = np.sum((y_true - np.mean(y_true)) ** 2)
    residual_variance = np.sum((y_true - y_pred) ** 2)

    r2 = 1 - residual_variance / total_variance

    return {
        "MSE": mse,
        "MAE": mae,
        "R2": r2
    }


if __name__ == "__main__":
    model, scaler, X_train, X_test, y_train, y_test = train_model()

    train_predictions = model.predict(X_train)
    test_predictions = model.predict(X_test)

    train_metrics = evaluate_model(y_train, train_predictions)
    test_metrics = evaluate_model(y_test, test_predictions)

    print("\nTRAINING RESULTS")
    for metric, value in train_metrics.items():
        print(f"{metric}: {value:.4f}")

    print("\nTEST RESULTS")
    for metric, value in test_metrics.items():
        print(f"{metric}: {value:.4f}")
