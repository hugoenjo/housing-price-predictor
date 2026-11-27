from sklearn.datasets import fetch_california_housing


def load_housing_data():
    """Load the California housing dataset as features and target."""
    dataset = fetch_california_housing(as_frame=True)

    X = dataset.data.copy()
    y = dataset.target.copy()

    return X, y