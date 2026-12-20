from dataclasses import dataclass

from app.clinical_predictor import ClinicalPredictor
from core.model import Model
from pipeline.evaluator import Evaluator
from utils.preprocessing import StandardScaler


@dataclass(frozen=True)
class VirusDiagnosisSystem:
    """Produit du Builder : composants prêts à être utilisés ensemble."""

    model: Model
    scaler: StandardScaler
    evaluator: Evaluator
    predictor: ClinicalPredictor
    feature_names: tuple[str, ...]
    metrics: dict[str, float]

    def diagnose(self, patient_data):
        """Effectue une prédiction sans réentraîner le modèle."""
        return self.predictor.diagnose(patient_data)

    def diagnose_payload(self, payload: dict):
        """Respecte l'ordre des caractéristiques appris lors de l'entraînement."""
        values = [payload[name] for name in self.feature_names]
        return {"diagnostic": self.diagnose(values)}
