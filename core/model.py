from abc import ABC, abstractmethod


class Model(ABC):
    """Interface commune : tout modèle doit offrir fit() et predict()."""

    @abstractmethod
    def fit(self, X, y):
        ...

    @abstractmethod
    def predict(self, X):
        """Retourne une probabilité d'infection dans [0, 1] par patient."""
        ...
