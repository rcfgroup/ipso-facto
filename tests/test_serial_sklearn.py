"""Tests for T2 scikit-learn rules — ipso.serial.sklearn.

The rule matches any ``sklearn.base.BaseEstimator`` and delegates the encoding to
skops (a zip of ``schema.json`` + ``*.npy`` arrays). The real acceptance criterion
is behavioural: a decoded model must predict identically.
"""

import json

import numpy as np
import pytest
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ipso.serial import decode, encode, standard_rules
from ipso.serial.sklearn import sklearn_rules

# Specific rules must precede the generic attrs rule (both see "is" nodes).
RULES = (*sklearn_rules(), *standard_rules())


def _fitted_classifier():
    X = np.array([[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]])
    y = np.array([0, 0, 1, 1, 0, 1])
    return LogisticRegression().fit(X, y)


class TestSklearnRule:
    def test_node_records_framework_and_format(self):
        node = encode(_fitted_classifier(), RULES)
        assert node["is"].endswith(".LogisticRegression")
        assert node["is"].startswith("sklearn.linear_model")
        assert node["framework"] == "sklearn"
        assert node["framework_version"] == sklearn.__version__
        assert node["format"] == "skops"

    def test_node_is_json_serialisable(self):
        node = encode(_fitted_classifier(), RULES)
        assert json.loads(json.dumps(node)) == node

    def test_unfitted_estimator_round_trips(self):
        loaded = decode(encode(LogisticRegression(C=0.5), RULES), RULES)
        assert isinstance(loaded, LogisticRegression)
        assert loaded.C == 0.5

    def test_round_trip_preserves_predictions(self):
        model = _fitted_classifier()
        loaded = decode(encode(model, RULES), RULES)
        X = np.array([[0.5], [2.5], [4.5]])
        assert isinstance(loaded, LogisticRegression)
        assert np.array_equal(loaded.predict(X), model.predict(X))
        assert np.allclose(loaded.predict_proba(X), model.predict_proba(X))

    def test_pipeline_round_trips(self):
        X = np.array([[0.0], [1.0], [2.0], [3.0]])
        y = np.array([0, 0, 1, 1])
        pipeline = Pipeline(
            [("scale", StandardScaler()), ("clf", LogisticRegression())]
        ).fit(X, y)
        loaded = decode(encode(pipeline, RULES), RULES)
        assert isinstance(loaded, Pipeline)
        assert np.array_equal(loaded.predict(X), pipeline.predict(X))
