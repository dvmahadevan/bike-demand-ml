from abc import ABC, abstractmethod


class BaseModel(ABC):
    name = "base"

    @abstractmethod
    def fit(self, X, y):
        ...

    @abstractmethod
    def predict(self, X):
        ...