"""Serialisation codec.

The core (:mod:`ipso.serial.codec`) is dependency-free and agnostic of EASUL,
IPSO and third-party libraries. :mod:`ipso.serial.rules` adds rules for common
Python / third-party types (numpy arrays, attrs classes); to keep this package
EASUL-free, EASUL rules live in :mod:`ipso.serial.easul` and are imported only
by callers that need them.
"""

from .codec import Rule, UnserialisableError
from .codec import decode as _decode
from .codec import encode as _encode
from .rules import standard_rules

#: Rules installed by the module-level :func:`encode` / :func:`decode`.
STANDARD_RULES = tuple(standard_rules())

__all__ = [
    "Rule",
    "STANDARD_RULES",
    "UnserialisableError",
    "decode",
    "encode",
    "standard_rules",
]


def encode(value, rules=STANDARD_RULES):
    """Encode ``value`` (default rules: standard Python / third-party types)."""
    return _encode(value, rules)


def decode(node, rules=STANDARD_RULES):
    """Decode ``node`` (default rules: standard Python / third-party types)."""
    return _decode(node, rules)
