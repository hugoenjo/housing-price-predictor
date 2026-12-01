
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split

from housing_predictor.data import load_housing_data
from housing_predictor.features import create_features
from housing_predictor.save_model import save_model


def tune_random_forest():
    """Tune, evaluate and save the best Random Forest model."""

    X, y = load_housing_data()
    X = create_features(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    parameter_distributions = {
        "n_estimators": [100, 200, 300, 400],
        "max_depth": [None, 10, 15, 20, 25, 30],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "max_features": [0.5, 0.75, 1.0]
    }

    model = RandomForestRegressor(
        random_state=42,
        n_jobs=-1
    )

    search = RandomizedSearchCV(
        estimator=model,
        param_distributions=parameter_distributions,
        n_iter=25,
        scoring="neg_mean_squared_error",
        cv=5,
        random_state=42,
        n_jobs=-1,
        verbose=1
    )

    print("SEARCHING FOR THE BEST HYPERPARAMETERS")
    print("-" * 60)

    search.fit(X_train, y_train)

    print("\nBEST PARAMETERS")
    print("-" * 60)

    for parameter, value in search.best_params_.items():
        print(f"{parameter}: {value}")

    print(f"\nBest cross-validation MSE: {-search.best_score_:.4f}")

    results = pd.DataFrame(search.cv_results_)
    results = results.sort_values("rank_test_score").head(5).copy()
    results["mean_test_MSE"] = -results["mean_test_score"]
    results["std_test_MSE"] = results["std_test_score"]

    print("\nTOP 5 CONFIGURATIONS")
    print("-" * 60)

    columns = [
        "rank_test_score",
        "mean_test_MSE",
        "std_test_MSE",
        "params"
    ]

    print(results[columns].to_string(index=False))

    # Evaluate the selected model on the untouched test set.
    best_model = search.best_estimator_
    predictions = best_model.predict(X_test)

    test_mse = mean_squared_error(y_test, predictions)
    test_mae = mean_absolute_error(y_test, predictions)
    test_r2 = r2_score(y_test, predictions)

    print("\nFINAL TEST RESULTS")
    print("-" * 60)
    print(f"MSE:  {test_mse:.4f}")
    print(f"MAE:  {test_mae:.4f}")
    print(f"R²:   {test_r2:.4f}")

    # Save the trained model and its expected feature columns.
    model_artifact = {
        "model": best_model,
        "feature_columns": list(X_train.columns),
        "target_name": "MedHouseVal"
    }

    save_model(model_artifact)

    print("\nThe test set was used only for final evaluation.")
    print("Optimization and model saving completed.")

    return search, {
        "MSE": test_mse,
        "MAE": test_mae,
        "R2": test_r2
    }


if __name__ == "__main__":
    tune_random_forest()
