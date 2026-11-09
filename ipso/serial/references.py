"""Rules for naming importable objects (functions and classes).

EASUL's components hold callables and classes:
`OperatorFactor(operator=operator.gt)`, `OperatorExpression(operator=operator.eq)`,
`FactorBars(theme=RedTheme)`. The plan cannot be serialised without including their names, therefore
 the plan records `{"__function__": "operator.eq"}` or
`{"__class__": "easul.visual.draw.theme.RedTheme"}`, which is auditable,
and the object is resolved by import on load.

This only works for importable objects. Things like lambda functions or a closure are not handled.
"""

from __future__ import annotations

import importlib
import inspect
import types
from typing import Any

from .codec import Recurse, Rule, UnserialisableError

#: Node keys naming an importable object.
FUNCTION_KEY = "__function__"
CLASS_KEY = "__class__"


def _is_function(value: Any) -> bool:
    return isinstance(value, types.BuiltinFunctionType) or inspect.isfunction(value)


def _is_class(value: Any) -> bool:
    return isinstance(value, type)


def _is_function_node(node: Any) -> bool:
    return isinstance(node, dict) and FUNCTION_KEY in node


def _is_class_node(node: Any) -> bool:
    return isinstance(node, dict) and CLASS_KEY in node


def qualified_name(obj: Any) -> str:
    """The importable name of ``obj``, preferring a public module.

    CPython's `operator.eq` lives in `_operator`, so the underscore is dropped when
    the public module exposes the same object — the plan reads better for it.
    """
    module = obj.__module__
    name = getattr(obj, "__qualname__", "")
    if module.startswith("_") and name:
        public = module.lstrip("_")
        try:
            if getattr(importlib.import_module(public), name) is obj:
                module = public
        except (ImportError, AttributeError):
            pass

    qualified = f"{module}.{name}"
    if "<" in qualified:
        raise UnserialisableError(
            f"Cannot serialise {obj!r}: only module-level functions and classes can "
            f"be named in a plan (lambdas and closures cannot)."
        )
    return qualified


def _import(qualified: str) -> Any:
    module_name, attribute = qualified.rsplit(".", 1)
    return getattr(importlib.import_module(module_name), attribute)


def is_reference_node(node: Any) -> bool:
    """True for a node naming an importable object."""
    return _is_function_node(node) or _is_class_node(node)


def resolve_reference(node: dict) -> Any:
    """Import the object a reference node names."""
    return _import(node.get(FUNCTION_KEY) or node[CLASS_KEY])


def _encode_function(value: Any, encode: Recurse) -> dict:
    return {FUNCTION_KEY: qualified_name(value)}


def _encode_class(value: Any, encode: Recurse) -> dict:
    return {CLASS_KEY: qualified_name(value)}


def _decode_reference(node: dict, decode: Recurse) -> Any:
    return _import(node.get(FUNCTION_KEY) or node[CLASS_KEY])


FUNCTION_RULE = Rule(
    name="function_reference",
    matches_value=_is_function,
    encode=_encode_function,
    decode=_decode_reference,
    matches_node=_is_function_node,
)

CLASS_REFERENCE_RULE = Rule(
    name="class_reference",
    matches_value=_is_class,
    encode=_encode_class,
    decode=_decode_reference,
    matches_node=_is_class_node,
)


def reference_rules() -> list[Rule]:
    """Rules for naming importable functions and classes."""
    return [FUNCTION_RULE, CLASS_REFERENCE_RULE]
