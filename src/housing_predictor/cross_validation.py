
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler as SklearnStandardScaler
from sklearn.linear_model import LinearRegression as SklearnLinearRegression

from housing_predictor.data import load_housing_data
from housing_predictor.features import create_features


def run_cross_validation():
    """Compare model stability using 5-fold cross-validation."""

    X, y = load_housing_data()
    X = create_features(X)

    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    models = {
        "Linear Regression": Pipeline([
            ("scaler", SklearnStandardScaler()),
            ("model", SklearnLinearRegression())
        ]),
        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            max_depth=None,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
    }

    print("\n5-FOLD CROSS-VALIDATION")
    print("-" * 60)

    results = {}

    for name, model in models.items():
        scores = cross_val_score(
            model,
            X,
            y,
            cv=cv,
            scoring="neg_mean_squared_error",
            n_jobs=1
        )

        mse_scores = -scores

        mean_mse = np.mean(mse_scores)
        std_mse = np.std(mse_scores)

        results[name] = {
            "mean_mse": mean_mse,
            "std_mse": std_mse,
            "fold_scores": mse_scores
        }

        print(f"\n{name}")
        print(f"Fold MSE: {np.round(mse_scores, 4)}")
        print(f"Mean MSE: {mean_mse:.4f}")
        print(f"Standard deviation: {std_mse:.4f}")

    best_model = min(
        results,
        key=lambda name: results[name]["mean_mse"]
    )

    print("\nCROSS-VALIDATION WINNER")
    print("-" * 60)
    print(best_model)
    print(f"Mean MSE: {results[best_model]['mean_mse']:.4f}")

    return results, best_model


if __name__ == "__main__":
    run_cross_validation()
