"""Rules for opaque objects stored as self-contained binary objects.

Some objects cannot be reduced into declarative parameters (e.g. LIME/SHAP
explainers, include closures which are needed at run time to produce row-level
explanations). Rebuilding them needs the training data, which may not be available in the package
(scale, cost, governance).

Therefore, such objects have to be stored whole, as a blob using ``opaque_rule``.

This rule supports specific predicates (class types) and the rule is usually a last resort in the codec.
Nothing is converted to a blob automatically, and the format is recorded so a user can see and
act on a non-auditable object.

Note: loading a blob WILL execute code inside it therefore declarative or parameterised rules
 are preferred if possible.
"""

from __future__ import annotations

import base64
import hashlib
import io
from typing import Any, Callable

from .codec import Recurse, Rule, UnserialisableError

#: Default blob format. cloudpickle handles closures/lambdas that stdlib pickle cannot.
DEFAULT_FORMAT = "cloudpickle"

#: Key identifying a blob node.
BLOB_KEY = "__blob__"


def _dump(value: Any, format: str) -> bytes:
    if format == "cloudpickle":
        import cloudpickle

        return cloudpickle.dumps(value)
    if format == "joblib":
        import joblib

        buffer = io.BytesIO()
        joblib.dump(value, buffer)
        return buffer.getvalue()
    raise UnserialisableError(f"Unknown blob format '{format}'")


def _load(data: bytes, format: str) -> Any:
    if format == "cloudpickle":
        import cloudpickle

        return cloudpickle.loads(data)
    if format == "joblib":
        import joblib

        return joblib.load(io.BytesIO(data))
    raise UnserialisableError(f"Unknown blob format '{format}'")


def _as_predicate(target: Any) -> Callable[[Any], bool]:
    if isinstance(target, type):
        return lambda value: isinstance(value, target)
    return target


def _is_blob_node(node: Any) -> bool:
    return isinstance(node, dict) and BLOB_KEY in node


def _decode_blob(node: dict, decode: Recurse) -> Any:
    payload = node[BLOB_KEY]
    data = base64.b64decode(payload["data"])
    digest = payload.get("sha256")
    if digest and hashlib.sha256(data).hexdigest() != digest:
        raise UnserialisableError(
            f"Blob checksum mismatch (format '{payload.get('format')}')"
        )
    return _load(data, payload["format"])


def opaque_rule(target: Any, format: str = DEFAULT_FORMAT) -> Rule:
    """Build a rule storing every ``target`` (a type or predicate) as a blob.

    Args:
        target: The type (or predicate) whose values are stored opaquely.
        format: Blob format — ``"cloudpickle"`` (default) or ``"joblib"``.
    """
    def encode_opaque(value: Any, encode: Recurse) -> dict:
        data = _dump(value, format)
        return {
            BLOB_KEY: {
                "format": format,
                "sha256": hashlib.sha256(data).hexdigest(),
                "data": base64.b64encode(data).decode("ascii"),
            }
        }

    name = getattr(target, "__name__", "predicate")
    return Rule(
        name=f"opaque:{name}",
        matches_value=_as_predicate(target),
        encode=encode_opaque,
        decode=_decode_blob,
        matches_node=_is_blob_node,
    )
