from core.dataset import Dataset
from core.logistic_regression import LogisticRegression
from core.neural_network import NeuralNetwork
from pipeline.trainer import Trainer
from pipeline.evaluator import Evaluator
from app.clinical_predictor import ClinicalPredictor
from app.api import diagnose_endpoint

ds = Dataset("data/patient_data.csv")
Xtr, ytr, Xte, yte = ds.split()

for model in (LogisticRegression(), NeuralNetwork()):
    trainer = Trainer(model)
    trainer.train(Xtr, ytr)                                   # entraînement
    print(type(model).__name__, Evaluator(model, trainer.scaler).evaluate(Xte, yte))
    predictor = ClinicalPredictor(model, trainer.scaler)      # prédiction (séparée)
    print("  Patient test ->", predictor.diagnose(Xte[0]))

print(diagnose_endpoint(model, trainer.scaler,
      {"temperature": 39.2, "toux": 1, "spo2": 90, "age": 70, "crp": 80}, ds.features))
