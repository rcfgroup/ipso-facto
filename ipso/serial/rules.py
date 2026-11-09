"""Rules for common Python / third-party types.

Agnostic of EASUL and IPSO — these use only ``attrs`` and ``numpy``, and
``importlib`` to reconstruct classes by their fully-qualified name.
"""

from __future__ import annotations

import importlib
from typing import Any

import attrs
import numpy as np

from .codec import Rule, Recurse

#: Key identifying a class-constructible object node.
CLASS_KEY = "is"


# ---------------------------------------------------------------------------
# numpy arrays
# ---------------------------------------------------------------------------

def _is_ndarray(value: Any) -> bool:
    return isinstance(value, np.ndarray)


def _encode_ndarray(value: np.ndarray, encode: Recurse) -> dict:
    return {"__ndarray__": value.tolist(), "dtype": str(value.dtype)}


def _is_ndarray_node(node: Any) -> bool:
    return isinstance(node, dict) and "__ndarray__" in node


def _decode_ndarray(node: dict, decode: Recurse) -> np.ndarray:
    return np.array(node["__ndarray__"], dtype=node["dtype"])


NDARRAY_RULE = Rule(
    name="ndarray",
    matches_value=_is_ndarray,
    encode=_encode_ndarray,
    decode=_decode_ndarray,
    matches_node=_is_ndarray_node,
)


# ---------------------------------------------------------------------------
# attrs objects — encoded as {<CLASS_KEY>: <fqn>, **constructor params}
# ---------------------------------------------------------------------------

def class_fqn(value: Any) -> str:
    """Fully-qualified name of a value's class."""
    cls = type(value)
    return f"{cls.__module__}.{cls.__qualname__}"


def is_class_node(node: Any) -> bool:
    """True for a ``{<CLASS_KEY>: <fqn>, **params}`` node."""
    return isinstance(node, dict) and CLASS_KEY in node


def decode_class_node(node: dict, decode: Recurse) -> Any:
    """Rebuild a class instance from a class node."""
    module_name, class_name = node[CLASS_KEY].rsplit(".", 1)
    cls = getattr(importlib.import_module(module_name), class_name)
    params = {name: decode(value) for name, value in node.items() if name != CLASS_KEY}
    return cls(**params)


def _is_attrs(value: Any) -> bool:
    return attrs.has(type(value))


def _encode_attrs(value: Any, encode: Recurse) -> dict:
    node = {CLASS_KEY: class_fqn(value)}
    for field in attrs.fields(type(value)):
        if not field.init:
            continue
        alias = getattr(field, "alias", None) or field.name
        node[alias] = encode(getattr(value, field.name))
    return node


ATTRS_RULE = Rule(
    name="attrs",
    matches_value=_is_attrs,
    encode=_encode_attrs,
    decode=decode_class_node,
    matches_node=is_class_node,
)


def standard_rules() -> list[Rule]:
    """Rules for common Python / third-party types, most specific first."""
    return [NDARRAY_RULE, ATTRS_RULE]
