
import pandas as pd

from housing_predictor.save_model import load_model


def predict_house(features):
    """Predict a house value using the saved Random Forest model."""

    artifact = load_model()

    model = artifact["model"]
    feature_columns = artifact["feature_columns"]

    input_data = pd.DataFrame([features])

    missing = set(feature_columns) - set(input_data.columns)

    if missing:
        raise ValueError(f"Missing features: {sorted(missing)}")

    input_data = input_data[feature_columns]

    prediction = model.predict(input_data)[0]

    return prediction


def ask_float(label, minimum=None):
    """Ask the user for a valid numerical value."""

    while True:
        try:
            value = float(input(f"{label}: "))

            if minimum is not None and value <= minimum:
                print(f"Enter a value greater than {minimum}.")
                continue

            return value

        except ValueError:
            print("Invalid input. Please enter a number.")


def run_prediction_app():
    """Run the interactive housing price prediction application."""

    print("\n" + "=" * 50)
    print("       CALIFORNIA HOUSING PRICE PREDICTOR")
    print("=" * 50)

    print("\nEnter the characteristics of the house:\n")

    features = {
        "MedInc": ask_float("Median income (in tens of thousands of dollars)", 0),
        "HouseAge": ask_float("Median house age (years)", 0),
        "AveRooms": ask_float("Average number of rooms", 0),
        "AveBedrms": ask_float("Average number of bedrooms", 0),
        "Population": ask_float("Block population", 0),
        "AveOccup": ask_float("Average household occupancy", 0),
        "Latitude": ask_float("Latitude"),
        "Longitude": ask_float("Longitude")
    }

    # Recreate the engineered features used during training.
    features["RoomsPerOccupant"] = (
        features["AveRooms"] / features["AveOccup"]
    )

    features["BedroomsRatio"] = (
        features["AveBedrms"] / features["AveRooms"]
    )

    prediction = predict_house(features)

    print("\n" + "=" * 50)
    print("              PREDICTION RESULT")
    print("=" * 50)

    print(f"\nEstimated house value: ${prediction * 100000:,.2f}")

    print("\nThis is a machine learning estimate, not a real market valuation.")
    print("=" * 50)


if __name__ == "__main__":
    run_prediction_app()
