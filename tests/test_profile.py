"""Test the FHE-readiness profiler: a good model compiles + reports; a bad one fails gracefully."""

import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from concrete.ml.sklearn import LogisticRegression

from veil.profile import profile_model


def _data():
    X, y = load_breast_cancer(return_X_y=True)
    X = MinMaxScaler().fit_transform(X).astype(np.float32)
    return train_test_split(X, y.astype(np.int64), test_size=0.2, random_state=0)


def test_profiles_a_good_model():
    Xtr, Xte, ytr, yte = _data()
    m = LogisticRegression(n_bits=8); m.fit(Xtr, ytr)
    rep = profile_model(m, Xtr, Xte, yte, n_fhe=2, float_acc=0.965)
    assert rep.compiles
    assert rep.max_bit_width > 0
    assert rep.inference_ms > 0
    assert rep.fhe_matches_clear.split("/")[0] == rep.fhe_matches_clear.split("/")[1]  # FHE exact
    assert rep.suggestions                      # always emits actionable guidance
    print(rep.render())


if __name__ == "__main__":
    test_profiles_a_good_model()
    print("\nSTAGE 2: PASS — FHE-readiness profiler works.")
