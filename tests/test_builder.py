import numpy as np
import pytest

from app.api import diagnose_endpoint
from core.dataset import Dataset
from core.logistic_regression import LogisticRegression
from core.neural_network import NeuralNetwork
from pipeline.builder import VirusModelBuilder
from pipeline.diagnosis_system import VirusDiagnosisSystem
from pipeline.trainer import build_diagnosis_system
from utils.preprocessing import StandardScaler


@pytest.fixture
def dataset(tmp_path):
    path = tmp_path / "synthetic.csv"
    path.write_text(
        "temperature,spo2,infecte\n"
        "36,99,0\n36.5,98,0\n37,97,0\n37.2,97,0\n"
        "38,94,1\n38.5,93,1\n39,91,1\n40,89,1\n"
    )
    return Dataset(path)


@pytest.mark.parametrize("model_class", [LogisticRegression, NeuralNetwork])
def test_build_complete_system(dataset, model_class):
    system = build_diagnosis_system(dataset, model_class(), test_ratio=0.25)
    assert isinstance(system, VirusDiagnosisSystem)
    assert isinstance(system.model, model_class)
    assert system.feature_names == ("temperature", "spo2")
    assert set(system.metrics) == {"accuracy", "precision", "recall", "f1"}
    assert all(0 <= score <= 1 for score in system.metrics.values())
    assert system.predictor.model is system.evaluator.model is system.model
    assert system.predictor.scaler is system.evaluator.scaler is system.scaler
    payload = {"spo2": 91, "temperature": 39}
    assert system.diagnose([39, 91]) in {"Infecté", "Sain"}
    assert system.diagnose_payload(payload) == diagnose_endpoint(
        system.model, system.scaler, payload, system.feature_names
    )


def test_scaler_uses_training_data_only(dataset):
    scaler = StandardScaler()
    system = build_diagnosis_system(
        dataset, LogisticRegression(), scaler=scaler, test_ratio=0.25, seed=3
    )
    X_train, _, X_test, y_test = dataset.split(0.25, 3)
    assert system.scaler is scaler
    np.testing.assert_allclose(scaler.mean, X_train.mean(axis=0))
    np.testing.assert_allclose(scaler.std, X_train.std(axis=0) + 1e-8)
    assert system.metrics == system.evaluator.evaluate(X_test, y_test)


def test_builder_rejects_out_of_order_steps(dataset):
    builder = VirusModelBuilder()
    with pytest.raises(RuntimeError):
        builder.build()
    assert builder.prepare_data(dataset) is builder
    with pytest.raises(RuntimeError):
        builder.train()
    assert builder.set_scaler().set_model(LogisticRegression()).train().evaluate() is builder
    assert isinstance(builder.build(), VirusDiagnosisSystem)
    with pytest.raises(RuntimeError):
        builder.build()


@pytest.mark.parametrize("ratio", [0, 1, -0.1, 0.99])
def test_builder_rejects_invalid_or_empty_split(dataset, ratio):
    with pytest.raises(ValueError):
        VirusModelBuilder().prepare_data(dataset, test_ratio=ratio)


def test_independent_systems(dataset):
    first = build_diagnosis_system(dataset, LogisticRegression(), seed=0)
    before = first.diagnose([39, 91])
    second = build_diagnosis_system(dataset, NeuralNetwork(), seed=1)
    assert first.scaler is not second.scaler
    assert first.model is not second.model
    assert first.diagnose([39, 91]) == before
