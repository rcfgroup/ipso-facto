"""Rules for visual metadata.

Metadata is overall state which is computed by EASUL visual elements.

This may contain explainers (opaque binary objects) and arrays of performance measures.
To support this, the metadata is encoded under a specific JSON key which is recognised by the plan writer.

This results in the data being pushed into a separate ``visuals/`` component rather than including it in
the plan file.

Decoding rebuilds an :class:`easul.visual.Metadata` which is subsequently passed to an appropriate
``Visual`` object which re-initialises it on construction.
"""

from __future__ import annotations

from typing import Any

from .codec import Recurse, Rule
from .rules import class_fqn

#: Reserved key marking an encoded metadata mapping.
METADATA_KEY = "__metadata__"


def _is_metadata(value: Any) -> bool:
    from easul.visual import Metadata

    return isinstance(value, Metadata)


def _is_metadata_node(node: Any) -> bool:
    return isinstance(node, dict) and METADATA_KEY in node


def _encode_metadata(value: Any, encode: Recurse) -> dict:
    return {METADATA_KEY: class_fqn(value), "data": encode(dict(value.data))}


def _decode_metadata(node: dict, decode: Recurse) -> Any:
    from easul.visual import Metadata

    return Metadata(decode(node["data"]))


METADATA_RULE = Rule(
    name="metadata",
    matches_value=_is_metadata,
    encode=_encode_metadata,
    decode=_decode_metadata,
    matches_node=_is_metadata_node,
)


def visual_rules() -> list[Rule]:
    """Rules for visual metadata. Register before the generic ``attrs`` rule."""
    return [METADATA_RULE]
