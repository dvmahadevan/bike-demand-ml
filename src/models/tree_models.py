from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from .base_model import BaseModel


class RandomForestModel(BaseModel):
    """Bagging: many deep trees on bootstrap samples, predictions averaged."""
    name = "Random Forest"

    def __init__(self, n_estimators=200, max_depth=None, min_samples_leaf=3,
                 max_features=0.5, random_state=42):
        self.model = RandomForestRegressor(
            n_estimators=n_estimators, max_depth=max_depth,
            min_samples_leaf=min_samples_leaf, max_features=max_features,
            random_state=random_state, n_jobs=-1)

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)


class GradientBoostingModel(BaseModel):
    """Boosting: shallow trees added sequentially, each fit to the
    negative gradient (residuals for squared error) of the current ensemble."""
    name = "Gradient Boosting"

    def __init__(self, n_estimators=300, learning_rate=0.1, max_depth=4,
                 subsample=0.8, random_state=42):
        self.model = GradientBoostingRegressor(
            n_estimators=n_estimators, learning_rate=learning_rate,
            max_depth=max_depth, subsample=subsample, random_state=random_state)

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)