import csv
import numpy as np


class Dataset:
    def __init__(self, path, target="infecte"):
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        self.features = [c for c in rows[0] if c != target]
        self.X = np.array([[float(r[c]) for c in self.features] for r in rows])
        self.y = np.array([float(r[target]) for r in rows])

    def split(self, test_ratio=0.2, seed=0):
        idx = np.random.default_rng(seed).permutation(len(self.y))
        cut = int(len(idx) * (1 - test_ratio))
        tr, te = idx[:cut], idx[cut:]
        return self.X[tr], self.y[tr], self.X[te], self.y[te]
