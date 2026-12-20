from app.clinical_predictor import ClinicalPredictor
from pipeline.diagnosis_system import VirusDiagnosisSystem
from pipeline.evaluator import Evaluator
from pipeline.trainer import Trainer
from utils.preprocessing import StandardScaler


class VirusModelBuilder:
    """Construit un système complet dans un ordre explicite et contrôlé."""

    def __init__(self):
        self._stage = "initial"

    def _require(self, stage):
        if self._stage != stage:
            raise RuntimeError(
                f"Étape invalide : état attendu '{stage}', état actuel '{self._stage}'."
            )

    def prepare_data(self, dataset, test_ratio=0.2, seed=0):
        self._require("initial")
        if not 0 < test_ratio < 1:
            raise ValueError("test_ratio doit être compris entre 0 et 1 (exclus).")
        X_train, y_train, X_test, y_test = dataset.split(test_ratio, seed)
        if len(y_train) == 0 or len(y_test) == 0:
            raise ValueError("Les ensembles d'entraînement et de test doivent être non vides.")
        self.X_train, self.y_train = X_train, y_train
        self.X_test, self.y_test = X_test, y_test
        self.feature_names = tuple(dataset.features)
        self._stage = "data"
        return self

    def set_scaler(self, scaler=None):
        self._require("data")
        self.scaler = scaler if scaler is not None else StandardScaler()
        self._stage = "scaler"
        return self

    def set_model(self, model):
        self._require("scaler")
        self.model = model
        self._stage = "model"
        return self

    def train(self):
        self._require("model")
        # Le scaler n'est ajusté que sur les données d'entraînement.
        Trainer(self.model, self.scaler).train(self.X_train, self.y_train)
        self._stage = "trained"
        return self

    def evaluate(self):
        self._require("trained")
        self.evaluator = Evaluator(self.model, self.scaler)
        self.metrics = self.evaluator.evaluate(self.X_test, self.y_test)
        self._stage = "evaluated"
        return self

    def build(self):
        self._require("evaluated")
        system = VirusDiagnosisSystem(
            model=self.model,
            scaler=self.scaler,
            evaluator=self.evaluator,
            predictor=ClinicalPredictor(self.model, self.scaler),
            feature_names=self.feature_names,
            metrics=dict(self.metrics),
        )
        self._stage = "built"
        return system
