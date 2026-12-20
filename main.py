from core.dataset import Dataset
from core.logistic_regression import LogisticRegression
from core.neural_network import NeuralNetwork
from pipeline.trainer import build_diagnosis_system


def main():
    dataset = Dataset("data/patient_data.csv")
    patient = {"temperature": 39.2, "toux": 1, "spo2": 90, "age": 70, "crp": 80}

    for model in (LogisticRegression(), NeuralNetwork()):
        system = build_diagnosis_system(dataset, model)
        print(type(model).__name__, system.metrics)
        print("  Exemple de diagnostic ->", system.diagnose_payload(patient))


if __name__ == "__main__":
    main()
