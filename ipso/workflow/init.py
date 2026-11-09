"""
YAML plan compiler — converts a raw Python structure (from YAML or dict) into
a fully instantiated plan tree, resolving forward references during compilation.

The $ prefix in YAML values marks a forward reference (e.g. next_step: $myplan.steps.end
resolves to the object stored under the key "myplan.steps.end" in the lookup).
"""

import re
import logging
from collections import namedtuple
from copy import copy

from attrs import define, field

from easul.util import create_package_class

LOG = logging.getLogger(__name__)

CLASS_NAME_PARAM = "is"


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@define(kw_only=True)
class ClassDefinition:
    class_name: str = field()
    kwargs: dict = field()
    key: str = field()

    def asinstance(self, placeholders):
        try:
            return create_package_class(
                self.class_name)(**create_instance(self.kwargs, placeholders)
            )
        except ValueError as ex:
            if str(ex).startswith("Empty module name"):
                raise ValueError(
                    f"Empty/incorrectly defined class name "
                    f"[class_name:{self.class_name}, kwargs:{self.kwargs}]"
                )
            raise
        except ModuleNotFoundError as ex:
            raise ValueError(
                f"Module not found in class definition "
                f"[exception:{ex}, class_name:{self.class_name}, kwargs:{self.kwargs}]"
            )


class Placeholder:
    """Represents a $-prefixed forward reference in the YAML."""
    def __init__(self, key):
        self.key = key

    def __repr__(self):
        return f"<Placeholder key={self.key}>"


ClassTree = namedtuple("ClassTree", ["tree", "lookup"])


# ---------------------------------------------------------------------------
# Instance creation
# ---------------------------------------------------------------------------

def create_instance(val, placeholders):
    if isinstance(val, list):
        for idx, v in enumerate(val):
            val[idx] = create_instance(v, placeholders)
    if isinstance(val, dict):
        for k, v in val.items():
            val[k] = create_instance(v, placeholders)
    if isinstance(val, Placeholder):
        resolved = placeholders.get(val.key)
        if resolved is None:
            raise KeyError(
                f"Placeholder '${val.key}' could not be resolved — "
                f"check that the referenced key exists in the plan."
            )
        return resolved
    if isinstance(val, ClassDefinition):
        if val.key in placeholders and not isinstance(placeholders.get(val.key), ClassDefinition):
            return placeholders.get(val.key)
        return val.asinstance(placeholders)
    return val


# ---------------------------------------------------------------------------
# TreeGenerator — parse structure into ClassDefinitions and Placeholders
# ---------------------------------------------------------------------------

class TreeGenerator:
    def __init__(self, class_signifier=CLASS_NAME_PARAM):
        self._class_signifier = class_signifier

    def create(self, definition):
        lookup = {}
        if isinstance(definition, dict):
            # Process each top-level entry (plan name) with lookup_key=None so that
            # all lookup keys are relative to the plan, not prefixed by the plan name.
            result = {
                k: self._create(copy(v), lookup, key=k, lookup_key=None)
                for k, v in definition.items()
            }
            return ClassTree(result, lookup)
        params = self._create(params=copy(definition), lookup=lookup, key=None, lookup_key=None)
        return ClassTree(params, lookup)

    def _create(self, params, lookup, key=None, lookup_key=None):
        if isinstance(params, dict):
            params = copy(params)
            class_name = params.pop(self._class_signifier, None)

            sub_params = {
                k: self._create(
                    copy(v), lookup, k,
                    lookup_key + "." + str(k) if lookup_key else str(k),
                )
                for k, v in params.items()
            }

            if not class_name:
                return sub_params

            try:
                class_type = create_package_class(class_name)
                # A mapping key is the object's name (the legacy convention); a list
                # index is only a position, so a sequence item keeps the name it was
                # given — passing ``key=None`` rather than the index.
                if hasattr(class_type, "name") and key is not None:
                    sub_params["name"] = key
                inst = ClassDefinition(class_name=class_name, kwargs=sub_params, key=lookup_key)
                if lookup_key is not None:
                    lookup[lookup_key] = inst
                return inst
            except TypeError as ex:
                _handle_missing_keyword(ex, class_name, sub_params)

        if isinstance(params, list):
            return [
                self._create(
                    p, lookup, None,
                    lookup_key + "." + str(idx) if lookup_key else str(idx),
                )
                for idx, p in enumerate(params)
            ]

        if isinstance(params, str):
            placeholder_key = _get_placeholder_key(params)
            if placeholder_key:
                params = Placeholder(placeholder_key)

        if lookup_key:
            lookup[lookup_key] = params

        return params


# ---------------------------------------------------------------------------
# instantiate_tree — compile pass: resolve all Placeholders
# ---------------------------------------------------------------------------

def instantiate_tree(definition):
    """
    Compile pass: walk the tree, collect all Placeholder references, resolve
    them to actual instances, then instantiate remaining ClassDefinitions.
    Raises KeyError for any unresolved reference.
    """
    placeholders = {}
    _populate_placeholders(definition.tree, definition.lookup, placeholders)

    for key in list(placeholders):
        placeholders[key] = create_instance(placeholders[key], placeholders)

    create_instance(definition.tree, placeholders)
    return definition.tree


def _populate_placeholders(obj, lookup, placeholders):
    if isinstance(obj, dict):
        for val in obj.values():
            _populate_placeholders(val, lookup, placeholders)
    elif isinstance(obj, list):
        for item in obj:
            _populate_placeholders(item, lookup, placeholders)
    elif isinstance(obj, ClassDefinition):
        for val in obj.kwargs.values():
            _populate_placeholders(val, lookup, placeholders)
    elif isinstance(obj, Placeholder):
        key = obj.key
        if key not in lookup:
            raise KeyError(
                f"Placeholder '${key}' references a key that does not exist in the plan. "
                f"Available keys: {sorted(lookup.keys())}"
            )
        _populate_placeholders(lookup[key], lookup, placeholders)
        if key not in placeholders:
            placeholders[key] = lookup[key]


# ---------------------------------------------------------------------------
# Error helpers
# ---------------------------------------------------------------------------

def _handle_missing_keyword(ex, class_name, params):
    msg = str(ex)
    for pattern, label in [
        (r"required positional argument[s]?: ('.+')", "required parameter(s)"),
        (r"required keyword-only argument[s]?: ('.+')", "required parameter(s)"),
        (r"got an unexpected keyword argument ('.+')", "unknown parameter"),
    ]:
        m = re.search(pattern, msg)
        if m:
            raise TypeError(f"Class '{class_name}': {label} {m.group(1)}")
    raise ex


def _get_placeholder_key(val):
    return val[1:] if isinstance(val, str) and val.startswith("$") else None
