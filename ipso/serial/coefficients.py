"""Rules for coefficients (supporting simple models stored as their fitted parameters).

A linear model's fitted state *is* its coefficients: for linear and logistic
regression the weights, intercept and class labels fully determine the
predictions. As JSON the model is kept auditable.

Only models whose fitted state is exactly this are covered, by explicit list:
anything with more (kernels, trees, scalers, pipelines) uses the skops rule
rather than being reconstructed approximately.
"""

from __future__ import annotations

import importlib
from typing import Any

from .codec import Recurse, Rule
from .rules import CLASS_KEY, class_fqn, is_class_node

#: Node marker identifying a coefficients-serialised model.
SERIALIZER = "coefficients"

#: Node key -> fitted attribute, for the state a linear model needs to predict.
FITTED_ATTRIBUTES = {
    "coefficients": "coef_",
    "intercept": "intercept_",
    "classes": "classes_",
}


def linear_models() -> tuple:
    """The model classes this rule covers, explicitly."""
    from sklearn.linear_model import (ElasticNet, Lasso, LinearRegression,
                                      LogisticRegression, Ridge, SGDClassifier,
                                      SGDRegressor)

    return (ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge,
            SGDClassifier, SGDRegressor)


def is_coefficient_model(value: Any) -> bool:
    """True for a fitted linear model this rule can reconstruct exactly."""
    return isinstance(value, linear_models()) and hasattr(value, "coef_")


def encode_coefficients(value: Any, encode: Recurse) -> dict:
    """Encode a fitted linear model as hyperparameters plus fitted arrays."""
    import sklearn

    node = {
        CLASS_KEY: class_fqn(value),
        "serializer": SERIALIZER,
        "sklearn_version": sklearn.__version__,
        "params": encode(value.get_params()),
    }
    for key, attribute in FITTED_ATTRIBUTES.items():
        if hasattr(value, attribute):
            node[key] = encode(getattr(value, attribute))
    return node


def decode_coefficients(node: dict, decode: Recurse) -> Any:
    """Rebuild the model and restore its fitted state."""
    module_name, class_name = node[CLASS_KEY].rsplit(".", 1)
    cls = getattr(importlib.import_module(module_name), class_name)

    model = cls(**decode(node["params"]))
    for key, attribute in FITTED_ATTRIBUTES.items():
        if key in node:
            setattr(model, attribute, decode(node[key]))
    return model


def _is_coefficients_node(node: Any) -> bool:
    return isinstance(node, dict) and node.get("serializer") == SERIALIZER


COEFFICIENTS_RULE = Rule(
    name="coefficients",
    matches_value=is_coefficient_model,
    encode=encode_coefficients,
    decode=decode_coefficients,
    matches_node=_is_coefficients_node,
)


def coefficient_rules() -> list[Rule]:
    """Rules storing fitted linear models as coefficients."""
    return [COEFFICIENTS_RULE]
