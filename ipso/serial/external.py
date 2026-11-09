"""Rules for external items referenced from a plan structure.

An item that the EASUL serialisation cannot identify (a fitted model, an array, an
opaque blob) is not embedded into the plan. The :class:`ExternalEntity` is used instead to
name where it lives in the package (e.g. ``algorithms/progression.json``).

``payload`` is the encoded codec node, held in memory during writing; it is
``None`` when the structure is read back, because only ``path`` is present.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

#: Reserved key marking an external reference in the serialised plan.
EXTERNAL_KEY = "__external__"


@dataclass(frozen=True)
class ExternalEntity:
    """A reference to an artefact stored outside the plan structure."""

    path: str
    payload: Any = None


def is_external_marker(value: Any) -> bool:
    """True for a ``{"__external__": path}`` wire mapping."""
    return (
        isinstance(value, dict)
        and len(value) == 1
        and EXTERNAL_KEY in value
    )


def to_wire(value: Any) -> Any:
    """Replace :class:`ExternalEntity` markers with their persisted mapping form."""
    if isinstance(value, ExternalEntity):
        return {EXTERNAL_KEY: value.path}
    if isinstance(value, dict):
        return {key: to_wire(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_wire(item) for item in value]
    return value


def from_wire(value: Any) -> Any:
    """Replace ``{"__external__": path}`` mappings with :class:`ExternalEntity`."""
    if is_external_marker(value):
        return ExternalEntity(value[EXTERNAL_KEY])
    if isinstance(value, dict):
        return {key: from_wire(item) for key, item in value.items()}
    if isinstance(value, list):
        return [from_wire(item) for item in value]
    return value
