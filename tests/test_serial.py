"""Tests for the generic codec — ipso.serial.

The core is agnostic: dispatch is on the *value* (encode) and on the *node
shape* (decode), never on an attribute or key name. No EASUL/IPSO knowledge.
"""

import json

import attrs
import numpy as np
import pytest

from ipso.serial import Rule, UnserialisableError, decode, encode


# ---------------------------------------------------------------------------
# Plain data (T0)
# ---------------------------------------------------------------------------

class TestPlainValues:
    @pytest.mark.parametrize("value", [None, True, False, 0, 1, -3, 1.5, "text", ""])
    def test_scalars_round_trip(self, value):
        assert decode(encode(value)) == value

    def test_nested_structures_round_trip(self):
        value = {"a": [1, 2, {"b": "c"}], "d": None, "e": [True, 3.0]}
        assert decode(encode(value)) == value

    def test_lists_round_trip(self):
        assert decode(encode([1, "two", None])) == [1, "two", None]

    def test_encoded_output_is_json_serialisable(self):
        value = {"a": [1, {"b": "c"}], "d": None}
        assert json.loads(json.dumps(encode(value))) == encode(value)


# ---------------------------------------------------------------------------
# numpy arrays
# ---------------------------------------------------------------------------

class TestNumpyRule:
    def test_ndarray_round_trips(self):
        arr = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        out = decode(encode(arr))
        assert isinstance(out, np.ndarray)
        assert out.dtype == arr.dtype
        assert out.shape == arr.shape
        assert np.array_equal(out, arr)

    def test_ndarray_node_shape(self):
        assert encode(np.array([1, 2, 3])) == {"__ndarray__": [1, 2, 3], "dtype": "int64"}

    def test_ndarray_node_is_json_serialisable(self):
        node = encode(np.array([1.5, 2.5]))
        assert json.loads(json.dumps(node)) == node

    def test_nested_ndarray_inside_plain_structure(self):
        value = {"roc": {"fpr": np.array([0.0, 1.0]), "n": 2}}
        out = decode(encode(value))
        assert np.array_equal(out["roc"]["fpr"], np.array([0.0, 1.0]))
        assert out["roc"]["n"] == 2


# ---------------------------------------------------------------------------
# attrs objects (generic — a local class, not an EASUL one)
# ---------------------------------------------------------------------------

@attrs.define
class Widget:
    value: int = 0
    label: str = "w"


class TestAttrsRule:
    def test_attrs_object_round_trips(self):
        node = encode(Widget(value=7, label="hi"))
        assert node["is"] == "test_serial.Widget"
        out = decode(node)
        assert isinstance(out, Widget)
        assert out.value == 7
        assert out.label == "hi"

    def test_node_contains_only_is_and_init_params(self):
        node = encode(Widget())
        init_aliases = {
            getattr(f, "alias", None) or f.name for f in attrs.fields(Widget) if f.init
        }
        assert set(node) == {"is"} | init_aliases


# ---------------------------------------------------------------------------
# Cycle guard
# ---------------------------------------------------------------------------

@attrs.define
class Chain:
    title: str
    child: object = None


class TestCycles:
    def test_self_referential_object_raises(self):
        node = Chain(title="a")
        node.child = node
        with pytest.raises(UnserialisableError, match="[Cc]ycle"):
            encode(node)


# ---------------------------------------------------------------------------
# Dispatch is by predicate on the value / node — never by key name
# ---------------------------------------------------------------------------

class _Opaque:
    pass


def _opaque_rule():
    return Rule(
        name="opaque",
        matches_value=lambda value: isinstance(value, _Opaque),
        encode=lambda value, encode: {"__opaque__": True},
        decode=lambda node, decode: _Opaque(),
        matches_node=lambda node: isinstance(node, dict) and "__opaque__" in node,
    )


class TestDispatchByPredicate:
    def test_custom_rule_selected_by_type_check(self):
        rules = [_opaque_rule()]
        assert isinstance(decode(encode(_Opaque(), rules), rules), _Opaque)

    def test_objects_serialise_under_any_key_name(self):
        for key in ("model", "title", "explainer", "anything"):
            node = encode({key: _Opaque()}, [_opaque_rule()])
            assert node[key]["__opaque__"] is True

    def test_unserialisable_objects_raise_under_any_key_name(self):
        for key in ("model", "title", "explainer", "anything"):
            with pytest.raises(UnserialisableError):
                encode({key: _Opaque()})

    def test_plain_values_under_conceptual_keys_are_not_special(self):
        value = {"model": "plain", "title": "x", "encoder": 3}
        assert encode(value) == value

    def test_unregistered_object_raises_naming_its_type(self):
        with pytest.raises(UnserialisableError, match="_Opaque"):
            encode(_Opaque())

    def test_rule_order_is_first_match_wins(self):
        def make(name):
            return Rule(
                name=name,
                matches_value=lambda value: isinstance(value, int),
                encode=lambda value, encode: {name: value},
                decode=lambda node, decode: node[name],
                matches_node=lambda node: isinstance(node, dict) and name in node,
            )
        rules = [make("first"), make("second")]
        assert encode(5, rules) == {"first": 5}
