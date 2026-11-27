import numpy as np
from core.model import Model
from core.optimizer import SGD


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


class LogisticRegression(Model):
    def __init__(self, optimizer=None, epochs=500):
        self.optimizer = optimizer or SGD(0.1)
        self.epochs = epochs
        self.w = None
        self.b = None

    def fit(self, X, y):
        n, d = X.shape
        self.w = np.zeros(d)
        self.b = np.zeros(1)
        for _ in range(self.epochs):
            err = sigmoid(X @ self.w + self.b) - y
            self.optimizer.step([self.w, self.b], [X.T @ err / n, np.array([err.mean()])])
        return self

    def predict(self, X):
        return sigmoid(np.atleast_2d(X) @ self.w + self.b)
