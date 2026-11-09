"""Generic serialisation rules and codec.

Dependency-free and agnostic: this module knows nothing about EASUL, IPSO or any
third-party library. It defines only the :class:`Rule` protocol and the graph
walk. Rules for concrete types live in sibling modules and are passed in.

The algorithm is a single traversal:

* **encode** — for each value, first matching rule (by predicate) wins; plain
  scalars/lists/mappings are handled structurally; anything else raises.
* **decode** — for each node, first matching rule (by node shape) wins; plain
  mappings/lists are walked; scalars are returned as-is.

A parameter is just a value in the graph, so its *name* is never consulted.
Rules are consulted in order, so register more specific node shapes before
generic ones (e.g. a model rule before the generic ``attrs`` rule).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

#: Encoder/decoder passed to a rule so it can recurse through the same walk.
Recurse = Callable[[Any], Any]


class UnserialisableError(TypeError):
    """Raised when no rule can encode a value (or decode a node)."""


@dataclass(frozen=True)
class Rule:
    """A codec rule for one kind of value.

    ``matches_value`` selects the rule when encoding; ``matches_node`` selects it
    when decoding (keyed on the node's own shape, e.g. ``"__ndarray__" in node``
    or ``"is" in node``). ``encode``/``decode`` receive a recurse callable so they
    can walk nested values through the same rule set.
    """

    name: str
    matches_value: Callable[[Any], bool]
    encode: Callable[[Any, Recurse], Any]
    decode: Callable[[Any, Recurse], Any]
    matches_node: Callable[[Any], bool]


def _is_scalar(value: Any) -> bool:
    return value is None or isinstance(value, (str, bool, int, float))


def _rule_for_value(value: Any, rules) -> Rule | None:
    for rule in rules:
        if rule.matches_value(value):
            return rule
    return None


def encode(value: Any, rules) -> Any:
    """Encode ``value`` into a JSON-compatible node using ``rules``."""
    return _encode(value, rules, set())


def _encode(value: Any, rules, active: set) -> Any:
    rule = _rule_for_value(value, rules)
    if rule is None and _is_scalar(value):
        return value

    key = id(value)
    if key in active:
        raise UnserialisableError(
            f"Cannot serialise a reference cycle: a value of type "
            f"'{type(value).__name__}' refers back to itself. References are not "
            f"supported yet."
        )
    active.add(key)
    try:
        recurse = lambda child: _encode(child, rules, active)
        if rule is not None:
            return rule.encode(value, recurse)
        if isinstance(value, (list, tuple)):
            return [recurse(child) for child in value]
        if isinstance(value, dict):
            return {name: recurse(child) for name, child in value.items()}
        raise UnserialisableError(
            f"Cannot serialise value of type '{type(value).__name__}': no rule "
            f"matched. Registered rules: {[rule.name for rule in rules]}"
        )
    finally:
        active.discard(key)


def decode(node: Any, rules) -> Any:
    """Decode a node produced by :func:`encode` using ``rules``."""
    for rule in rules:
        if rule.matches_node(node):
            return rule.decode(node, lambda child: decode(child, rules))
    if isinstance(node, dict):
        return {name: decode(child, rules) for name, child in node.items()}
    if isinstance(node, list):
        return [decode(child, rules) for child in node]
    return node
