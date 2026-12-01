
from pathlib import Path

import joblib


def save_model(model, save_path="models/housing_random_forest.joblib"):
    """Save a trained model to disk."""

    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, output_path)

    print(f"Model saved to: {output_path}")

    return output_path


def load_model(load_path="models/housing_random_forest.joblib"):
    """Load a previously saved model."""

    model_path = Path(load_path)

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    model = joblib.load(model_path)

    print(f"Model loaded from: {model_path}")

    return model
