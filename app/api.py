from app.clinical_predictor import ClinicalPredictor


def diagnose_endpoint(model, scaler, payload: dict, feature_names):
    """Simule un endpoint API : payload JSON -> {'diagnostic': ...}."""
    x = [payload[f] for f in feature_names]
    return {"diagnostic": ClinicalPredictor(model, scaler).diagnose(x)}
