from utils.preprocessing import StandardScaler


class Trainer:
    """Responsable UNIQUEMENT de l'entraînement."""

    def __init__(self, model, scaler=None):
        self.model = model
        self.scaler = scaler or StandardScaler()

    def train(self, X, y):
        self.model.fit(self.scaler.fit_transform(X), y)
        return self.model
