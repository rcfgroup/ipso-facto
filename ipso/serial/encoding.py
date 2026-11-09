"""Rules for input encoders.

An encoder provides an algorithm with an *input* 'transformer', so it is part of the model's
definition and is included in the package. This supports easily auditable table-based encoders as JSON.
A package with an encoder (see :mod:`ipso.code`) has it imported on load, so the class resolves from the package
rather than from ipso.

An object is determined to be an encoder when it has ``encode_field`` and ``encode_dataset`` methods
and an ``encodings`` dictionary mapping.
"""

from __future__ import annotations

import importlib
from typing import Any

from .codec import Recurse, Rule
from .rules import CLASS_KEY, class_fqn

#: Node shape marker: an encoder node is a class node with encoding tables.
ENCODINGS_KEY = "encodings"

#: Class name an encoder node must name — the plan records the class it was built
#: from, and only encoders of that shape are rebuilt here.
ENCODER_CLASS_NAME = "TabularEncoder"


def is_encoder(value: Any) -> bool:
    """True for an object EASUL's data layer would accept as an encoder."""
    return (
        callable(getattr(value, "encode_field", None))
        and callable(getattr(value, "encode_dataset", None))
        and isinstance(getattr(value, "encodings", None), dict)
    )


def _is_encoder_node(node: Any) -> bool:
    return (
        isinstance(node, dict)
        and ENCODINGS_KEY in node
        and str(node.get(CLASS_KEY, "")).endswith(f".{ENCODER_CLASS_NAME}")
    )


def _encode_encoder(value: Any, encode: Recurse) -> dict:
    return {CLASS_KEY: class_fqn(value), ENCODINGS_KEY: encode(dict(value.encodings))}


def _decode_encoder(node: dict, decode: Recurse) -> Any:
    module_name, class_name = node[CLASS_KEY].rsplit(".", 1)
    cls = getattr(importlib.import_module(module_name), class_name)

    return cls(encodings=decode(node[ENCODINGS_KEY]))


ENCODER_RULE = Rule(
    name="tabular_encoder",
    matches_value=is_encoder,
    encode=_encode_encoder,
    decode=_decode_encoder,
    matches_node=_is_encoder_node,
)


def encoding_rules() -> list[Rule]:
    """Rules for input encoders."""
    return [ENCODER_RULE]
