
import numpy as np
from sklearn.model_selection import train_test_split

from housing_predictor.data import load_housing_data, split_data
from housing_predictor.features import create_features
from housing_predictor.model import LinearRegression, RidgeRegression
from housing_predictor.preprocessing import StandardScaler
from housing_predictor.evaluate import evaluate_model
from housing_predictor.diagnostics import plot_residuals


def compare_models():
    """Compare models and analyze errors in capped and uncapped targets."""

    X, y = load_housing_data()
    X = create_features(X)

    X_train_full, X_test, y_train_full, y_test = split_data(X, y)

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=0.2,
        random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    results = []

    linear_model = LinearRegression(
        learning_rate=0.01,
        n_iterations=2000
    )
    linear_model.fit(X_train_scaled, y_train)

    linear_metrics = evaluate_model(
        y_val,
        linear_model.predict(X_val_scaled)
    )

    results.append({
        "name": "LinearRegression",
        "alpha": None,
        "model": linear_model,
        "validation_mse": linear_metrics["MSE"]
    })

    alphas = [0.001, 0.01, 0.1, 1.0, 10.0]

    for alpha in alphas:
        ridge_model = RidgeRegression(
            learning_rate=0.01,
            n_iterations=2000,
            alpha=alpha
        )
        ridge_model.fit(X_train_scaled, y_train)

        predictions = ridge_model.predict(X_val_scaled)
        metrics = evaluate_model(y_val, predictions)

        results.append({
            "name": "RidgeRegression",
            "alpha": alpha,
            "model": ridge_model,
            "validation_mse": metrics["MSE"]
        })

    best_result = min(
        results,
        key=lambda result: result["validation_mse"]
    )

    print("\nVALIDATION RESULTS")
    print("-" * 60)

    for result in results:
        print(
            f"{result['name']:18} "
            f"alpha={str(result['alpha']):>6} "
            f"MSE={result['validation_mse']:.4f}"
        )

    print("\nSELECTED MODEL")
    print("-" * 60)
    print(f"Model: {best_result['name']}")
    print(f"Alpha: {best_result['alpha']}")
    print(f"Validation MSE: {best_result['validation_mse']:.4f}")

    # Evaluate on the untouched test set.
    test_predictions = best_result["model"].predict(X_test_scaled)
    test_metrics = evaluate_model(y_test, test_predictions)

    print("\nOVERALL TEST RESULTS")
    print("-" * 60)

    for metric, value in test_metrics.items():
        print(f"{metric}: {value:.4f}")

    # Separate observations at the dataset's recorded price cap.
    price_cap = 5.00001
    capped_mask = np.isclose(y_test, price_cap)
    uncapped_mask = ~capped_mask

    print("\nTEST RESULTS BY PRICE GROUP")
    print("-" * 60)

    groups = [
        ("Capped prices", capped_mask),
        ("Uncapped prices", uncapped_mask)
    ]

    for group_name, mask in groups:
        count = int(np.sum(mask))

        print(f"\n{group_name}: {count} observations")

        if count == 0:
            print("No observations in this group.")
            continue

        group_metrics = evaluate_model(
            y_test[mask],
            test_predictions[mask]
        )

        for metric, value in group_metrics.items():
            print(f"{metric}: {value:.4f}")

    # Generate residual diagnostics for the complete test set.
    figure_path = plot_residuals(y_test, test_predictions)

    print("\nRESIDUAL ANALYSIS")
    print("-" * 60)
    print(f"Residual plots saved to: {figure_path}")

    return results, best_result, test_metrics


if __name__ == "__main__":
    compare_models()

