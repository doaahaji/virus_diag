from utils.preprocessing import StandardScaler


class Trainer:
    """Responsable UNIQUEMENT de l'entraînement."""

    def __init__(self, model, scaler=None):
        self.model = model
        self.scaler = scaler if scaler is not None else StandardScaler()

    def train(self, X, y):
        self.model.fit(self.scaler.fit_transform(X), y)
        return self.model


def build_diagnosis_system(dataset, model, *, scaler=None, test_ratio=0.2, seed=0):
    """Orchestre les étapes du Builder sans exposer leur assemblage au client."""
    # Import local : le Builder réutilise Trainer pour l'entraînement.
    from pipeline.builder import VirusModelBuilder

    return (
        VirusModelBuilder()
        .prepare_data(dataset, test_ratio, seed)
        .set_scaler(scaler)
        .set_model(model)
        .train()
        .evaluate()
        .build()
    )
