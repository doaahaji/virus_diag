from utils import metrics


class Evaluator:
    def __init__(self, model, scaler):
        self.model, self.scaler = model, scaler

    def evaluate(self, X, y):
        pred = (self.model.predict(self.scaler.transform(X)) >= 0.5).astype(int)
        return {"accuracy": metrics.accuracy(y, pred), "precision": metrics.precision(y, pred),
                "recall": metrics.recall(y, pred), "f1": metrics.f1(y, pred)}
