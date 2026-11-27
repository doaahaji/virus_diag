import numpy as np
import pytest

from app.api import diagnose_endpoint
from app.clinical_predictor import ClinicalPredictor
from core.dataset import Dataset
from utils.metrics import accuracy, f1


class FixedModel:
    def __init__(self, score):
        self.score = score

    def predict(self, features):
        return np.full(len(features), self.score)


@pytest.mark.parametrize(("score", "expected"), [(0.49, "Sain"), (0.5, "Infecté")])
def test_diagnosis_threshold(score, expected):
    assert ClinicalPredictor(FixedModel(score)).diagnose([1, 2]) == expected


def test_api_returns_diagnosis():
    result = diagnose_endpoint(FixedModel(0.9), None, {"temperature": 38}, ["temperature"])
    assert result == {"diagnostic": "Infecté"}


def test_dataset_split_is_repeatable(tmp_path):
    csv_path = tmp_path / "synthetic.csv"
    csv_path.write_text("temperature,infecte\n36,0\n37,0\n38,1\n39,1\n")
    dataset = Dataset(csv_path)
    train, train_labels, test, test_labels = dataset.split(test_ratio=0.5)
    assert dataset.features == ["temperature"]
    assert sorted(np.concatenate([train, test]).ravel()) == [36, 37, 38, 39]
    assert len(train_labels) == len(test_labels) == 2
    np.testing.assert_array_equal(train, dataset.split(test_ratio=0.5)[0])


def test_metrics():
    labels = np.array([1, 1, 0, 0])
    predictions = np.array([1, 0, 1, 0])
    assert accuracy(labels, predictions) == 0.5
    assert f1(labels, predictions) == 0.5
