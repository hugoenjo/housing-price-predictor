
import pandas as pd


def create_features(X):
    """Create additional features from the original housing variables."""

    required_columns = [
        "AveRooms",
        "AveBedrms",
        "AveOccup"
    ]

    missing = [column for column in required_columns if column not in X.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    X_new = X.copy()

    # Average rooms per household occupant.
    X_new["RoomsPerOccupant"] = (
        X_new["AveRooms"] / X_new["AveOccup"].replace(0, float("nan"))
    )

    # Proportion of bedrooms among all rooms.
    X_new["BedroomsRatio"] = (
        X_new["AveBedrms"] / X_new["AveRooms"].replace(0, float("nan"))
    )

    return X_new
