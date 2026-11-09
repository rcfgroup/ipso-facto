"""Tests for coefficient serialisation of simple models — ipso.serial.coefficients.

A linear model's fitted state *is* its coefficients, so storing them as JSON keeps
the model auditable: a reviewer can read the parameters and the hyperparameters
that produced them. Models with more fitted state than that keep the skops rule.
"""

import json

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression

from ipso.serial import decode, encode
from ipso.serial.coefficients import SERIALIZER, coefficient_rules
from ipso.serial.plan import default_rules
from ipso.serial.rules import standard_rules

RULES = (*coefficient_rules(), *standard_rules())


def _classifier():
    rng = np.random.default_rng(0)
    features = rng.random((60, 4))
    target = (features[:, 0] + features[:, 1] > 1).astype(int)
    return LogisticRegression(max_iter=500, C=0.75).fit(features, target), features


def _regressor():
    rng = np.random.default_rng(1)
    features = rng.random((60, 3))
    return LinearRegression().fit(features, features @ [2.0, -1.0, 0.5] + 3.0), features


class TestEncoding:
    def test_marks_the_node_as_coefficients(self):
        model, _ = _classifier()
        node = encode(model, RULES)
        assert node["serializer"] == SERIALIZER
        assert node["is"] == "sklearn.linear_model._logistic.LogisticRegression"

    def test_records_the_hyperparameters(self):
        model, _ = _classifier()
        assert encode(model, RULES)["params"]["C"] == 0.75
        assert encode(model, RULES)["params"]["max_iter"] == 500

    def test_the_node_is_readable_json(self):
        model, _ = _classifier()
        text = json.dumps(encode(model, RULES))
        assert "coefficients" in text and "intercept" in text
        assert "__blob__" not in text and "base64" not in text


class TestRoundTrip:
    def test_classifier_predicts_identically(self):
        model, features = _classifier()
        rebuilt = decode(json.loads(json.dumps(encode(model, RULES))), RULES)

        assert isinstance(rebuilt, LogisticRegression)
        assert np.array_equal(rebuilt.predict(features), model.predict(features))
        assert np.array_equal(rebuilt.predict_proba(features), model.predict_proba(features))

    def test_regressor_predicts_identically(self):
        model, features = _regressor()
        rebuilt = decode(json.loads(json.dumps(encode(model, RULES))), RULES)

        assert isinstance(rebuilt, LinearRegression)
        assert np.array_equal(rebuilt.predict(features), model.predict(features))

    def test_classifier_keeps_its_classes(self):
        model, _ = _classifier()
        rebuilt = decode(encode(model, RULES), RULES)
        assert np.array_equal(rebuilt.classes_, model.classes_)


class TestRuleOrdering:
    def test_default_rules_prefer_coefficients_for_linear_models(self):
        model, _ = _classifier()
        assert encode(model, default_rules())["serializer"] == SERIALIZER

    def test_models_with_more_fitted_state_keep_the_skops_rule(self):
        rng = np.random.default_rng(2)
        features = rng.random((40, 3))
        forest = RandomForestClassifier(n_estimators=5, random_state=0).fit(
            features, (features[:, 0] > 0.5).astype(int))

        node = encode(forest, default_rules())
        assert node["framework"] == "sklearn"
        assert "serializer" not in node
