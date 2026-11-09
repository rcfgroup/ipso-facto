"""Tests for opaque-object (blob) rules — ipso.serial.blob.

Opaque objects are stored as self-contained blobs, explicitly opted in per type.
No value is ever blobbed automatically.
"""

import base64
import json

import numpy as np
import pytest
from lime.lime_tabular import LimeTabularExplainer

from ipso.serial import UnserialisableError, decode, encode, standard_rules
from ipso.serial.blob import DEFAULT_FORMAT, opaque_rule


class _Holder:
    """Holds a lambda — stdlib pickle cannot serialise this."""

    def __init__(self):
        self.fn = lambda x: x + 1


RULES = (opaque_rule(_Holder), *standard_rules())


class TestOpaqueRule:
    def test_explicitly_registered_object_becomes_a_blob(self):
        payload = encode(_Holder(), RULES)["__blob__"]
        assert payload["format"] == DEFAULT_FORMAT
        assert payload["sha256"]
        assert base64.b64decode(payload["data"])

    def test_node_is_json_serialisable(self):
        node = encode(_Holder(), RULES)
        assert json.loads(json.dumps(node)) == node

    def test_round_trip_preserves_behaviour(self):
        loaded = decode(encode(_Holder(), RULES), RULES)
        assert isinstance(loaded, _Holder)
        assert loaded.fn(1) == 2

    def test_unregistered_objects_still_raise(self):
        class Other:
            pass

        with pytest.raises(UnserialisableError):
            encode(Other(), RULES)

    def test_tampered_payload_fails_checksum(self):
        node = encode(_Holder(), RULES)
        node["__blob__"]["data"] = base64.b64encode(b"nonsense").decode()
        with pytest.raises(UnserialisableError, match="checksum"):
            decode(node, RULES)

    def test_unknown_format_raises(self):
        node = {"__blob__": {"format": "mystery", "data": base64.b64encode(b"x").decode()}}
        with pytest.raises(UnserialisableError, match="mystery"):
            decode(node, RULES)


class TestLimeExplainer:
    """A real explainer: no save/load, holds a lambda, needs to explain new rows."""

    RULES = (opaque_rule(LimeTabularExplainer), *standard_rules())

    @staticmethod
    def _explainer():
        X = np.random.RandomState(0).rand(40, 3)
        return LimeTabularExplainer(
            X, feature_names=["a", "b", "c"], class_names=["no", "yes"],
            mode="classification", random_state=0,
        )

    def test_round_trip_preserves_discretizer_state(self):
        explainer = self._explainer()
        loaded = decode(encode(explainer, self.RULES), self.RULES)
        assert isinstance(loaded, LimeTabularExplainer)
        assert loaded.discretizer.means == explainer.discretizer.means

    def test_round_trip_can_explain_a_new_row_identically(self):
        explainer = self._explainer()
        loaded = decode(encode(explainer, self.RULES), self.RULES)

        predict = lambda x: np.column_stack([1 - x[:, 0], x[:, 0]])
        original = explainer.explain_instance(np.array([0.5, 0.5, 0.5]), predict,
                                              num_features=3, num_samples=500)
        rebuilt = loaded.explain_instance(np.array([0.5, 0.5, 0.5]), predict,
                                          num_features=3, num_samples=500)
        assert dict(original.local_exp) == dict(rebuilt.local_exp)
