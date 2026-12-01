
import pandas as pd
from sklearn.preprocessing import PolynomialFeatures


class PolynomialFeatureTransformer:

    def __init__(self, degree=2):
        if degree < 1:
            raise ValueError("degree must be at least 1.")

        self.degree = degree
        self.transformer = PolynomialFeatures(
            degree=degree,
            include_bias=False
        )
        self.feature_names = None

    def fit(self, X):
        self.transformer.fit(X)
        self.feature_names = self.transformer.get_feature_names_out(
            X.columns if isinstance(X, pd.DataFrame) else None
        )
        return self

    def transform(self, X):
        if self.feature_names is None:
            raise ValueError("The transformer must be fitted first.")

        transformed = self.transformer.transform(X)

        return pd.DataFrame(
            transformed,
            columns=self.feature_names,
            index=X.index if isinstance(X, pd.DataFrame) else None
        )

    def fit_transform(self, X):
        return self.fit(X).transform(X)
