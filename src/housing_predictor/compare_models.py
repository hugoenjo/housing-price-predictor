

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

from housing_predictor.data import load_housing_data
from housing_predictor.features import create_features
from housing_predictor.model import LinearRegression, RidgeRegression
from housing_predictor.preprocessing import StandardScaler
from housing_predictor.polynomial import PolynomialFeatureTransformer
from housing_predictor.evaluate import evaluate_model
from housing_predictor.diagnostics import plot_residuals


def prepare_data():
    """Load, engineer and split the dataset."""

    X, y = load_housing_data()
    X = create_features(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def train_and_compare(X_train, X_val, y_train, y_val):
    """Train all candidate models and compare validation MSE."""

    results = {}
    models = {}

    # Scale original features for linear models.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    # 1. Linear regression.
    linear = LinearRegression(
        learning_rate=0.01,
        n_iterations=2000
    )
    linear.fit(X_train_scaled, y_train)

    models["Linear regression"] = (
        linear,
        scaler,
        "scaled"
    )

    results["Linear regression"] = evaluate_model(
        y_val, linear.predict(X_val_scaled)
    )["MSE"]

    # 2. Ridge regression with different alpha values.
    for alpha in [0.001, 0.01, 0.1, 1.0, 10.0]:
        ridge = RidgeRegression(
            learning_rate=0.01,
            n_iterations=2000,
            alpha=alpha
        )
        ridge.fit(X_train_scaled, y_train)

        name = f"Ridge alpha={alpha}"

        models[name] = (
            ridge,
            scaler,
            "scaled"
        )

        results[name] = evaluate_model(
            y_val, ridge.predict(X_val_scaled)
        )["MSE"]

    # 3. Polynomial regression, degree 2.
    polynomial = PolynomialFeatureTransformer(degree=2)

    X_train_poly = polynomial.fit_transform(X_train)
    X_val_poly = polynomial.transform(X_val)

    poly_scaler = StandardScaler()
    X_train_poly_scaled = poly_scaler.fit_transform(X_train_poly)
    X_val_poly_scaled = poly_scaler.transform(X_val_poly)

    poly_model = LinearRegression(
        learning_rate=0.01,
        n_iterations=2000
    )
    poly_model.fit(X_train_poly_scaled, y_train)

    models["Polynomial degree 2"] = (
        poly_model,
        (polynomial, poly_scaler),
        "polynomial"
    )

    results["Polynomial degree 2"] = evaluate_model(
        y_val, poly_model.predict(X_val_poly_scaled)
    )["MSE"]

    # 4. Random Forest.
    forest = RandomForestRegressor(
        n_estimators=100,
        max_depth=None,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    forest.fit(X_train, y_train)

    models["Random Forest"] = (
        forest,
        None,
        "raw"
    )

    results["Random Forest"] = evaluate_model(
        y_val, forest.predict(X_val)
    )["MSE"]

    return results, models


def predict_with_model(name, model_info, X):
    """Generate predictions using the selected model."""

    model, transformer, mode = model_info

    if mode == "scaled":
        X_transformed = transformer.transform(X)
        return model.predict(X_transformed)

    if mode == "polynomial":
        polynomial, scaler = transformer
        X_poly = polynomial.transform(X)
        X_scaled = scaler.transform(X_poly)
        return model.predict(X_scaled)

    return model.predict(X)


def analyze_price_groups(y_true, y_pred):
    """Analyze errors by actual house price."""

    results = pd.DataFrame({
        "Actual": np.asarray(y_true),
        "Predicted": np.asarray(y_pred)
    })

    results["AbsoluteError"] = abs(
        results["Actual"] - results["Predicted"]
    )

    results["PriceRange"] = pd.cut(
        results["Actual"],
        bins=[0, 1, 2, 3, 4, np.inf],
        labels=[
            "0-100k",
            "100k-200k",
            "200k-300k",
            "300k-400k",
            "400k+"
        ]
    )

    print("\nERROR ANALYSIS BY ACTUAL PRICE")
    print("-" * 60)

    print(
        results.groupby(
            "PriceRange",
            observed=False
        ).agg(
            Observations=("Actual", "size"),
            MAE=("AbsoluteError", "mean"),
            MeanActual=("Actual", "mean"),
            MeanPredicted=("Predicted", "mean")
        ).round(4)
    )

    # The dataset's target is capped at approximately $500,000.
    capped = results["Actual"] >= 5.0

    print("\nCAPPED AND UNCAPPED PRICES")
    print("-" * 60)

    for label, mask in [
        ("Capped", capped),
        ("Uncapped", ~capped)
    ]:
        subset = results[mask]

        if len(subset) == 0:
            continue

        metrics = evaluate_model(
            subset["Actual"],
            subset["Predicted"]
        )

        print(f"\n{label}: {len(subset)} observations")
        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")


def analyze_geography(X_test, y_test, y_pred):
    """Analyze prediction errors across geographic regions."""

    geo = pd.DataFrame({
        "Latitude": X_test["Latitude"].to_numpy(),
        "Longitude": X_test["Longitude"].to_numpy(),
        "Actual": np.asarray(y_test),
        "Predicted": np.asarray(y_pred)
    })

    geo["AbsoluteError"] = abs(
        geo["Actual"] - geo["Predicted"]
    )

    geo["LatitudeZone"] = pd.qcut(
        geo["Latitude"],
        q=4,
        duplicates="drop"
    )

    geo["LongitudeZone"] = pd.qcut(
        geo["Longitude"],
        q=4,
        duplicates="drop"
    )

    analysis = geo.groupby(
        ["LatitudeZone", "LongitudeZone"],
        observed=False
    ).agg(
        Observations=("AbsoluteError", "size"),
        MAE=("AbsoluteError", "mean"),
        MeanActual=("Actual", "mean"),
        MeanPredicted=("Predicted", "mean")
    ).dropna()

    print("\nGEOGRAPHICAL ERROR ANALYSIS")
    print("-" * 60)

    print(analysis.sort_values("MAE", ascending=False).round(4))

    print("\nWORST GEOGRAPHICAL REGIONS")
    print(analysis.nlargest(5, "MAE").round(4))

    print("\nBEST GEOGRAPHICAL REGIONS")
    print(analysis.nsmallest(5, "MAE").round(4))


def plot_feature_importance(model, feature_names):
    """Plot Random Forest feature importance."""

    importances = pd.Series(
        model.feature_importances_,
        index=feature_names
    ).sort_values()

    output_path = "results/figures/feature_importance.png"

    plt.figure(figsize=(10, 6))
    importances.plot(kind="barh")
    plt.title("Random Forest Feature Importance")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

    print(f"\nFeature importance plot saved to: {output_path}")


def run_experiment():
    """Run the complete model comparison and analysis."""

    print("PREPARING DATA")
    print("-" * 60)

    X_train, X_val, X_test, y_train, y_val, y_test = prepare_data()

    print(f"Training observations: {len(X_train)}")
    print(f"Validation observations: {len(X_val)}")
    print(f"Test observations: {len(X_test)}")

    print("\nTRAINING AND COMPARING MODELS")
    print("-" * 60)

    results, models = train_and_compare(
        X_train, X_val, y_train, y_val
    )

    print("\nVALIDATION RESULTS")
    print("-" * 60)

    for name, mse in sorted(results.items(), key=lambda item: item[1]):
        print(f"{name:<30} MSE = {mse:.4f}")

    best_name = min(results, key=results.get)
    best_model_info = models[best_name]

    print("\nSELECTED MODEL")
    print("-" * 60)
    print(f"Model: {best_name}")
    print(f"Validation MSE: {results[best_name]:.4f}")

    # Evaluate the selected model on the test set only once.
    test_predictions = predict_with_model(
        best_name,
        best_model_info,
        X_test
    )

    test_metrics = evaluate_model(y_test, test_predictions)

    print("\nFINAL TEST RESULTS")
    print("-" * 60)

    for metric, value in test_metrics.items():
        print(f"{metric}: {value:.4f}")

    # Further analysis of the selected model.
    analyze_price_groups(y_test, test_predictions)

    analyze_geography(X_test, y_test, test_predictions)

    plot_residuals(
        y_test,
        test_predictions,
        save_path="results/figures/residual_analysis.png"
    )

    print("\nResidual plot saved to results/figures/residual_analysis.png")

    # Feature importance, when Random Forest is selected.
    if best_name == "Random Forest":
        plot_feature_importance(
            best_model_info[0],
            X_train.columns
        )

    print("\nEXPERIMENT COMPLETED")


if __name__ == "__main__":
    run_experiment()
