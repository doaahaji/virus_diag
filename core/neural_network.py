import numpy as np
from core.model import Model
from core.optimizer import SGD
from core.logistic_regression import sigmoid


class NeuralNetwork(Model):
    """Réseau à une couche cachée (tanh) et sortie sigmoïde."""

    def __init__(self, hidden=8, optimizer=None, epochs=800, seed=0):
        self.hidden, self.epochs = hidden, epochs
        self.optimizer = optimizer or SGD(0.1)
        self.rng = np.random.default_rng(seed)

    def fit(self, X, y):
        n, d = X.shape
        self.W1 = self.rng.normal(0, 0.5, (d, self.hidden))
        self.b1 = np.zeros(self.hidden)
        self.W2 = self.rng.normal(0, 0.5, self.hidden)
        self.b2 = np.zeros(1)
        for _ in range(self.epochs):
            h = np.tanh(X @ self.W1 + self.b1)
            out = sigmoid(h @ self.W2 + self.b2)
            d_out = (out - y) / n
            dW2, db2 = h.T @ d_out, np.array([d_out.sum()])
            d_h = np.outer(d_out, self.W2) * (1 - h ** 2)
            dW1, db1 = X.T @ d_h, d_h.sum(axis=0)
            self.optimizer.step([self.W1, self.b1, self.W2, self.b2], [dW1, db1, dW2, db2])
        return self

    def predict(self, X):
        h = np.tanh(np.atleast_2d(X) @ self.W1 + self.b1)
        return sigmoid(h @ self.W2 + self.b2)
