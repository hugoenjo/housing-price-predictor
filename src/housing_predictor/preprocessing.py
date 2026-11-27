import numpy as np


class StandardScaler:

    def __init__(self):
        self.mean = None
        self.std = None
        self.n_features = None

    def fit(self, X):
        """Calculate the mean and standard deviation of each feature."""
        X = np.asarray(X, dtype=float)

        if X.ndim != 2 or X.shape[0] == 0:
            raise ValueError("X must be a non-empty two-dimensional array.")

        self.mean = np.mean(X, axis=0)
        self.std = np.std(X, axis=0)
        self.n_features = X.shape[1]

        # Avoid division by zero for constant features.
        self.std[self.std == 0] = 1.0

        return self

    def transform(self, X):
        """Standardize features using previously calculated statistics."""
        if self.mean is None or self.std is None:
            raise ValueError("The scaler must be fitted before transforming data.")

        X = np.asarray(X, dtype=float)

        if X.ndim != 2:
            raise ValueError("X must be a two-dimensional array.")

        if X.shape[1] != self.n_features:
            raise ValueError("X must contain the same number of features used during fitting.")

        return (X - self.mean) / self.std

    def fit_transform(self, X):
        """Fit the scaler and standardize the data."""
        return self.fit(X).transform(X)
