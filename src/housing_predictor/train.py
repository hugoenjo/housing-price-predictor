from housing_predictor.data import load_housing_data, split_data
from housing_predictor.model import LinearRegression
from housing_predictor.preprocessing import StandardScaler


def train_model():
    """Load, split, preprocess and train the housing price model."""

    # 1. Load the dataset
    X, y = load_housing_data()

    # 2. Split into training and testing sets
    X_train, X_test, y_train, y_test = split_data(X, y)

    # 3. Fit the scaler only on training data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    # 4. Apply the same transformation to test data
    X_test_scaled = scaler.transform(X_test)

    # 5. Initialize and train the model
    model = LinearRegression(
        learning_rate=0.01,
        n_iterations=2000
    )

    model.fit(X_train_scaled, y_train)

    return (
        model,
        scaler,
        X_train_scaled,
        X_test_scaled,
        y_train,
        y_test
    )


if __name__ == "__main__":
    model, scaler, X_train, X_test, y_train, y_test = train_model()

    print("Model training completed.")
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    print(f"Initial MSE: {model.loss_history[0]:.6f}")
    print(f"Final MSE: {model.loss_history[-1]:.6f}")
