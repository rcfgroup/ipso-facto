"""Rules for scikit-learn estimators

sk-learn estimators (e.g. derived from ``sklearn.base.BaseEstimator``) are serialised using the `skops
<https://skops.readthedocs.io>` library which will not load types it does not recognise unless they are explicitly trusted,
so for scikit-learn specific estimators it is portable and a better option than cloudpickle.

The output is a binary object containing a JSON description of the estimator and its parameters and ``*.npy`` arrays.

The rule base64-encodes the skops object into a node in a JSON-compatible form.

The codec does not move data into a file - this is done by the package writer based on the size.

Like the EASUL rules, this module is imported explicitly — ``import ipso.serial``
does not pull in scikit-learn.
"""

from __future__ import annotations

from typing import Any

import skops.io
import sklearn
from sklearn.base import BaseEstimator

from .codec import Recurse, Rule
from .rules import class_fqn

#: Value of the node's ``format`` field.
FORMAT = "skops"


def _is_estimator(value: Any) -> bool:
    return isinstance(value, BaseEstimator)


def _is_estimator_node(node: Any) -> bool:
    return isinstance(node, dict) and node.get("framework") == "sklearn"


def _encode_estimator(value: Any, encode: Recurse) -> dict:
    import base64

    return {
        "is": class_fqn(value),
        "framework": "sklearn",
        "framework_version": sklearn.__version__,
        "format": FORMAT,
        "data": base64.b64encode(skops.io.dumps(value)).decode("ascii"),
    }


def _decode_estimator(node: dict, decode: Recurse) -> Any:
    import base64

    return skops.io.loads(base64.b64decode(node["data"]))


SKLEARN_RULE = Rule(
    name="sklearn",
    matches_value=_is_estimator,
    encode=_encode_estimator,
    decode=_decode_estimator,
    matches_node=_is_estimator_node,
)


def sklearn_rules() -> list[Rule]:
    """scikit-learn rules, most specific first. Register before the generic
    ``attrs`` rule, which also claims ``{is: ...}`` nodes."""
    return [SKLEARN_RULE]
