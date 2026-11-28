import numpy as np
from sklearn.linear_model import Ridge
from .base_model import BaseModel


class RidgeScratch(BaseModel):
    """Ridge regression trained with batch gradient descent.
    Loss: (1/2n)||y - Xw - b||^2 + (alpha/2n)||w||^2  (intercept not penalized).
    Same minimizer as sklearn's Ridge."""
    name = "Ridge (scratch GD)"

    def __init__(self, alpha=1.0, lr=0.1, n_iter=10000):
        self.alpha, self.lr, self.n_iter = alpha, lr, n_iter
        self.w, self.b, self.loss_history = None, 0.0, []

    def fit(self, X, y):
        n, d = X.shape
        self.w, self.b, self.loss_history = np.zeros(d), 0.0, []
        for _ in range(self.n_iter):
            resid = X @ self.w + self.b - y
            grad_w = X.T @ resid / n + self.alpha * self.w / n
            grad_b = resid.mean()
            self.w -= self.lr * grad_w
            self.b -= self.lr * grad_b
            self.loss_history.append(
                0.5 * np.mean(resid ** 2) + self.alpha * np.sum(self.w ** 2) / (2 * n))
        return self

    def predict(self, X):
        return X @ self.w + self.b


class RidgeSklearn(BaseModel):
    name = "Ridge (sklearn)"

    def __init__(self, alpha=1.0):
        self.model = Ridge(alpha=alpha)

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)