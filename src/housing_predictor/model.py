import numpy as np


class LinearRegression:

    def __init__(self, learning_rate=0.01, n_iterations=1000):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations

        self.weights = None
        self.bias = None
        self.loss_history = []

    def _forward(self, X):
        """Calculate predictions using the current weights and bias."""
        return np.dot(X, self.weights) + self.bias

    def _compute_loss(self, y_true, y_pred):
        """Calculate the Mean Squared Error."""
        return np.mean((y_true - y_pred) ** 2)

    def _compute_gradients(self, X, y_true, y_pred):
        """Calculate the gradients of the MSE loss."""
        n = len(y_true)
        errors = y_pred - y_true

        dw = (2 / n) * np.dot(X.T, errors)
        db = (2 / n) * np.sum(errors)

        return dw, db

    def _update_parameters(self, dw, db):
        """Update weights and bias using gradient descent."""
        self.weights -= self.learning_rate * dw
        self.bias -= self.learning_rate * db

    def fit(self, X, y):
        """Train the model using gradient descent."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)

        if X.ndim != 2:
            raise ValueError("X must be a two-dimensional array.")

        if len(X) != len(y):
            raise ValueError("X and y must contain the same number of samples.")

        self.weights = np.zeros(X.shape[1])
        self.bias = 0.0
        self.loss_history = []

        for _ in range(self.n_iterations):
            y_pred = self._forward(X)

            loss = self._compute_loss(y, y_pred)
            self.loss_history.append(loss)

            dw, db = self._compute_gradients(X, y, y_pred)
            self._update_parameters(dw, db)

        return self

    def predict(self, X):
        """Generate predictions using the trained model."""
        if self.weights is None or self.bias is None:
            raise ValueError("The model must be trained before making predictions.")

        X = np.asarray(X, dtype=float)

        if X.ndim != 2:
            raise ValueError("X must be a two-dimensional array.")

        if X.shape[1] != len(self.weights):
            raise ValueError("X must contain the same number of features used during training.")

        return self._forward(X)


class RidgeRegression(LinearRegression):

    def __init__(self, learning_rate=0.01, n_iterations=1000, alpha=0.1):
        super().__init__(learning_rate, n_iterations)

        if alpha < 0:
            raise ValueError("alpha must be non-negative.")

        self.alpha = alpha

    def _compute_loss(self, y_true, y_pred):
        """Calculate MSE plus the L2 regularization penalty."""
        mse = super()._compute_loss(y_true, y_pred)
        penalty = self.alpha * np.sum(self.weights ** 2)

        return mse + penalty

    def _compute_gradients(self, X, y_true, y_pred):
        """Calculate gradients including the L2 regularization term."""
        dw, db = super()._compute_gradients(
            X, y_true, y_pred
        )

        dw += 2 * self.alpha * self.weights

        return dw, db
