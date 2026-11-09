"""Rules which are EASUL-specific

Importing this module pulls in EASUL. It is only used for specific EASUL rules.
"""


from __future__ import annotations

from typing import Any

from .codec import Recurse, Rule
from .rules import CLASS_KEY, class_fqn, is_class_node


def _is_data_schema(value: Any) -> bool:
    from easul.data import DataSchema

    return isinstance(value, DataSchema)


def _encode_data_schema(value: Any, encode: Recurse) -> dict:
    """EASUL's DataSchema is a UserDict, not an attrs class, so it states its
    constructor parameters (``schema``, ``y_names``) explicitly."""
    return {
        CLASS_KEY: class_fqn(value),
        "schema": encode(dict(value.data)),
        "y_names": encode(list(value.y_names)),
    }


def _is_data_schema_node(node: Any) -> bool:
    """True only for a DataSchema node — ``is_class_node`` alone matches every
    class node, which would claim them all before later rules see them."""
    if not is_class_node(node):
        return False
    from easul.data import DataSchema

    # class_fqn describes an *instance*; compare the class's own name.
    return node[CLASS_KEY] == f"{DataSchema.__module__}.{DataSchema.__qualname__}"


def restore_option_keys(schema: dict) -> dict:
    """Restore JSON-stringified option keys (``{"1": "Male"}`` → ``{1: "Male"}``).

    JSON stringifies mapping keys, so EASUL's integer option keys (the
    ``pre_convert: integer`` convention) come back as strings and no longer match
    the value being validated.
    """
    restored = {}
    for name, spec in schema.items():
        if isinstance(spec, dict) and "options" in spec:
            spec = dict(spec)
            spec["options"] = {
                int(key) if str(key).lstrip("-").isdigit() else key: label
                for key, label in spec["options"].items()
            }
        restored[name] = spec
    return restored


def _decode_data_schema(node: dict, decode: Recurse) -> Any:
    from easul.data import DataSchema

    return DataSchema(
        schema=restore_option_keys(decode(node["schema"])),
        y_names=decode(node["y_names"]),
    )


DATA_SCHEMA_RULE = Rule(
    name="data_schema",
    matches_value=_is_data_schema,
    encode=_encode_data_schema,
    decode=_decode_data_schema,
    matches_node=_is_data_schema_node,
)


def easul_rules() -> list[Rule]:
    """EASUL-specific rules, most specific first."""
    return [DATA_SCHEMA_RULE]


#: Packages whose objects are the explainers EASUL's visual elements create.
EXPLAINER_PACKAGES = ("lime", "shap")


def _is_explainer(value: Any) -> bool:
    return type(value).__module__.split(".", 1)[0] in EXPLAINER_PACKAGES


def explainer_rules() -> list[Rule]:
    """Rules storing the explainers EASUL's visual elements produce as blobs.

    LIME/SHAP explainers hold closures and the training data, so they cannot be
    reduced to parameters (see :mod:`ipso.serial.blob`). They are part of
    :func:`~ipso.serial.plan.default_rules`, so a package round-trips without the
    caller declaring anything.
    """
    from .blob import opaque_rule

    return [opaque_rule(_is_explainer)]
