"""Plan serialisation — the plan layer of a package (`core/plan.json`).

Encodes an EASUL :class:`~easul.plan.Plan` into a declarative data structure
understood by builder functions.

This supports:
* **references** — any object in a named catalog (``steps``, ``algorithms``,
  ``sources``, ``visuals``, ``schemas``, ``states``) through the use of a dollar notation (e.g. ``$steps.end``
  etc.), so elements within the plan are referenced and not duplicated;
* **external items** — these are values the EASUL builder does not recognise (fitted
  models, arrays, opaque blobs) are replaced by an :class:`ExternalEntity`
  naming where they live in the package. The path to the serialised item is the only thing written into the plan.

"""

from __future__ import annotations

import hashlib
import logging
from collections import Counter
from collections.abc import Callable, Mapping
from typing import Any

import attrs
import json

from .codec import decode as codec_decode
from .codec import encode as codec_encode
from .easul import restore_option_keys
from .external import ExternalEntity, from_wire, to_wire
from .rules import class_fqn

LOG = logging.getLogger(__name__)

#: EASUL Plan catalogs, in emission order.
CATALOGS = ("steps", "algorithms", "sources", "visuals", "schemas", "states")


def _is_external_node(node: Any) -> bool:
    """True for a codec node the EASUL builder cannot interpret."""
    return isinstance(node, dict) and (
        "__ndarray__" in node or "__blob__" in node
        or "__metadata__" in node or "framework" in node or "serializer" in node
    )


def _reference_index(plan) -> dict[int, str]:
    """Map ``id(entity) -> "catalog.name"`` for every catalogued entity."""
    index: dict[int, str] = {}
    for catalog in CATALOGS:
        entities = getattr(plan, catalog, None) or {}
        for name in list(entities.keys()):
            index[id(entities[name])] = f"{catalog}.{name}"
    return index


def _external_path(segments: tuple, node: Any, paths: set[str]) -> str:
    if len(segments) >= 2 and segments[0] in CATALOGS:
        base = f"{segments[0]}/{segments[1]}"
    else:
        digest = hashlib.sha1(repr(node).encode()).hexdigest()[:12]
        base = f"external/{digest}"
    path = f"{base}.json"
    if path in paths:
        path = f"{base}.{segments[-1]}.json"
    paths.add(path)
    return path


def _encode_value(value, index, rules, paths, segments, allow_ref: bool = True) -> Any:
    if allow_ref and id(value) in index:
        return f"${index[id(value)]}"
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, (list, tuple)):
        return [
            _encode_value(item, index, rules, paths, segments + (n,))
            for n, item in enumerate(value)
        ]
    if isinstance(value, dict):
        return {
            key: _encode_value(item, index, rules, paths, segments + (key,))
            for key, item in value.items()
        }
    if attrs.has(type(value)):
        node = {"is": class_fqn(value)}
        for field in attrs.fields(type(value)):
            if not field.init:
                continue
            alias = getattr(field, "alias", None) or field.name
            node[alias] = _encode_value(getattr(value, field.name), index, rules,
                                        paths, segments + (alias,))
        return node

    node = codec_encode(value, rules)
    if not _is_external_node(node):
        return node
    return ExternalEntity(_external_path(segments, node, paths), node)


def element_names(element) -> list[str]:
    """Every element name in ``element``'s element tree, in render order."""
    names = [element.name] if hasattr(element, "name") else []
    for child in getattr(element, "elements", None) or ():
        names.extend(element_names(child))
    return names


def duplicate_element_names(plan) -> dict[str, list[str]]:
    """Visual name → the element names it repeats.

    Element names identify an element when its visual renders — a container writes it
    as its HTML ``id``/``name``, a composite looks its generated children up by it, a
    SHAP element names its matplotlib figure with it — so repeats within one visual are
    a mistake worth reporting. They are not a reason to refuse to save: unnamed and
    repeated elements are legal, and a plan may be written before it is finished.
    """
    duplicates = {}
    for name, visual in (getattr(plan, "visuals", None) or {}).items():
        counts = Counter(element_names(visual))
        repeated = sorted(element for element, count in counts.items() if count > 1)
        if repeated:
            duplicates[name] = repeated
    return duplicates


def encode_plan(plan, rules) -> dict:
    """Encode ``plan`` into an EASUL-native structure with external markers."""
    for visual_name, names in duplicate_element_names(plan).items():
        LOG.warning(
            "Visual '%s' has elements sharing a name (%s); element names are HTML ids "
            "and figure names when rendered, so they should be unique within a visual",
            visual_name, ", ".join(names))

    index = _reference_index(plan)
    paths: set[str] = set()
    structure: dict = {"is": class_fqn(plan), "title": plan.title}
    for catalog in CATALOGS:
        entities = getattr(plan, catalog, None) or {}
        structure[catalog] = {
            name: _encode_value(entities[name], index, rules, paths,
                                (catalog, name), allow_ref=False)
            for name in list(entities.keys())
        }
    return structure


def external_payloads(structure) -> dict[str, Any]:
    """Collect ``path -> node`` for every external marker carrying a payload."""
    found: dict[str, Any] = {}

    def walk(value):
        if isinstance(value, ExternalEntity):
            if value.payload is not None:
                found[value.path] = value.payload
        elif isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(structure)
    return found


def _resolve(value, rules, load: Callable[[str], Any] | None):
    if isinstance(value, ExternalEntity):
        node = value.payload
        if node is None and load is not None:
            node = load(value.path)
        if node is None:
            raise ValueError(
                f"External artefact '{value.path}' has no payload and no loader"
            )
        return codec_decode(node, rules)
    if isinstance(value, dict):
        return {key: _resolve(item, rules, load) for key, item in value.items()}
    if isinstance(value, list):
        return [_resolve(item, rules, load) for item in value]
    return value


def decode_plan(structure, plan_name: str, rules, load: Callable[[str], Any] | None = None):
    """Rebuild a Plan from a structure produced by :func:`encode_plan`.

    ``load(path) -> node`` supplies artefact nodes when the structure carries no
    payload (e.g. it was read back from YAML).
    """
    from ipso.workflow.builder import DataPlanBuilder

    resolved = _resolve_references(_restore_schema_options(_resolve(structure, rules, load)))
    plans = DataPlanBuilder(structure={plan_name: resolved}).build_plans()
    return plans[plan_name]


def _resolve_references(value):
    """Replace reference nodes with the objects they name.

    EASUL's builder instantiates the plan's ``is`` nodes itself, so a named function
    or class (``{"__function__": "operator.eq"}``) would otherwise reach an algorithm
    as a plain dict — an `OperatorFactor`'s operator has to be callable.
    """
    from .references import is_reference_node, resolve_reference

    if is_reference_node(value):
        return resolve_reference(value)
    if isinstance(value, dict):
        return {key: _resolve_references(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_resolve_references(item) for item in value]
    return value


def _restore_schema_options(value):
    """Restore the option keys of DataSchema nodes embedded in the structure.

    EASUL's builder instantiates the embedded ``is`` nodes itself, so the codec's
    ``DataSchema`` rule never sees them and JSON's stringified mapping keys would
    survive into the plan — leaving a schema that rejects, say, ``sex=2``.
    """
    if isinstance(value, dict):
        if str(value.get("is", "")).endswith("DataSchema") and isinstance(value.get("schema"), dict):
            value = {**value, "schema": restore_option_keys(value["schema"])}
        return {key: _restore_schema_options(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_restore_schema_options(item) for item in value]
    return value


def default_rules(*extra) -> tuple:
    """The system's rule set: simple models as coefficients, other models,
    EASUL objects (including the explainers its visual elements create), ipso's
    input encoders and visual metadata, any ``extra`` rules, then standard types.
    Used for every plan ipso encodes or decodes."""
    from .coefficients import coefficient_rules
    from .easul import easul_rules, explainer_rules
    from .encoding import encoding_rules
    from .references import reference_rules
    from .rules import standard_rules
    from .sklearn import sklearn_rules
    from .visual import visual_rules

    return (*coefficient_rules(), *sklearn_rules(), *easul_rules(),
            *encoding_rules(), *reference_rules(), *explainer_rules(),
            *visual_rules(), *extra, *standard_rules())


def plan_to_json(structure) -> str:
    """Serialise a structure, rendering external markers as ``__external__``."""
    return json.dumps(to_wire(structure), indent=2)


def plan_from_json(text: str):
    """Parse JSON into a structure, turning ``__external__`` into markers."""
    return from_wire(json.loads(text))
