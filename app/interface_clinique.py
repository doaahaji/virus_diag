from app.clinical_predictor import ClinicalPredictor


def run(model, scaler, feature_names):
    predictor = ClinicalPredictor(model, scaler)
    print("--- Interface clinique ---")
    values = [float(input(f"{name} : ")) for name in feature_names]
    print("Diagnostic :", predictor.diagnose(values))
