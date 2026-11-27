import numpy as np


def _counts(y, pred):
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    return tp, tn, fp, fn


def accuracy(y, pred):
    tp, tn, fp, fn = _counts(y, pred); return (tp + tn) / len(y)


def precision(y, pred):
    tp, _, fp, _ = _counts(y, pred); return tp / (tp + fp) if tp + fp else 0.0


def recall(y, pred):
    tp, _, _, fn = _counts(y, pred); return tp / (tp + fn) if tp + fn else 0.0


def f1(y, pred):
    p, r = precision(y, pred), recall(y, pred); return 2 * p * r / (p + r) if p + r else 0.0
