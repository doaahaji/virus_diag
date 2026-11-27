import numpy as np


class ClinicalPredictor:
    """Exercice 1 : reçoit un modèle DÉJÀ entraîné, et ne fait que diagnostiquer.

    Fonctionne avec tout objet ayant une méthode predict() (duck typing / polymorphisme).
    """

    def __init__(self, model, scaler=None, threshold=0.5):
        self.model = model
        self.scaler = scaler
        self.threshold = threshold

    def diagnose(self, patient_data):
        x = np.atleast_2d(np.asarray(patient_data, dtype=float))
        if self.scaler is not None:
            x = self.scaler.transform(x)
        prediction = float(np.ravel(self.model.predict(x))[0])
        return "Infecté" if prediction >= self.threshold else "Sain"
