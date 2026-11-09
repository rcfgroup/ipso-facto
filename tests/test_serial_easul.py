"""Tests for EASUL-specific codec rules — ipso.serial.easul.

EASUL's ``attrs`` classes are covered by the generic rules; only ``DataSchema``
(a ``UserDict``) needs an EASUL-specific rule.
"""

import attrs
import numpy as np
import pytest
from easul.data import DataSchema
from easul.step import EndStep, StartStep
from lime.lime_tabular import LimeTabularExplainer

from ipso.serial import UnserialisableError, decode, encode, standard_rules
from ipso.serial.blob import BLOB_KEY
from ipso.serial.easul import easul_rules, explainer_rules
from ipso.serial.plan import default_rules

RULES = tuple(easul_rules()) + tuple(standard_rules())


class TestEasulAttrsObjects:
    def test_end_step_round_trips(self):
        node = encode(EndStep(title="End"))
        assert node["is"] == "easul.step.EndStep"
        assert node["title"] == "End"
        out = decode(node)
        assert isinstance(out, EndStep)
        assert out.title == "End"

    def test_node_contains_only_is_and_init_params(self):
        node = encode(EndStep(title="End"))
        init_aliases = {
            getattr(f, "alias", None) or f.name for f in attrs.fields(EndStep) if f.init
        }
        assert set(node) == {"is"} | init_aliases

    def test_nested_declarative_object(self):
        out = decode(encode(StartStep(title="Start", next_step=EndStep(title="End"))))
        assert isinstance(out, StartStep)
        assert isinstance(out.next_step, EndStep)
        assert out.next_step.title == "End"

    def test_cycle_raises(self):
        a = StartStep(title="a", next_step=EndStep(title="x"))
        b = StartStep(title="b", next_step=a)
        a.next_step = b
        with pytest.raises(UnserialisableError, match="[Cc]ycle"):
            encode(a)


class TestDataSchema:
    def test_schema_round_trips(self):
        schema = DataSchema(
            schema={"age": {"type": "number"}, "sex": {"type": "number"}},
            y_names=["age"],
        )
        node = encode(schema, RULES)
        assert node["is"] == "easul.data.DataSchema"
        out = decode(node, RULES)
        assert isinstance(out, DataSchema)
        assert dict(out) == dict(schema)
        assert out.y_names == ["age"]

    def test_schema_is_not_encoded_as_a_plain_dict(self):
        schema = DataSchema(schema={"age": {"type": "number"}}, y_names=["age"])
        assert decode(encode(schema, RULES), RULES).__class__ is DataSchema

    def test_category_option_keys_are_restored_as_ints_after_json(self):
        import json

        schema = DataSchema(
            schema={"y": {"type": "category", "options": {0: "No", 1: "Yes"}}},
            y_names=["y"],
        )
        # JSON stringifies mapping keys; they must come back as ints
        node = json.loads(json.dumps(encode(schema, RULES)))
        restored = decode(node, RULES)
        assert set(restored["y"]["options"]) == {0, 1}


class TestExplainerRules:
    """EASUL's visual elements create LIME/SHAP explainers as metadata.

    They hold closures and the training data, so they cannot be reduced to
    parameters — ipso's default rules store them as blobs, with no opt-in.
    """

    @staticmethod
    def _explainer():
        X = np.random.RandomState(0).rand(40, 3)
        return LimeTabularExplainer(
            X, feature_names=["a", "b", "c"], class_names=["no", "yes"],
            mode="classification", random_state=0,
        )

    def test_explainer_rules_store_an_explainer_as_a_blob(self):
        rules = tuple(explainer_rules()) + tuple(standard_rules())
        node = encode(self._explainer(), rules)
        assert BLOB_KEY in node
        assert isinstance(decode(node, rules), LimeTabularExplainer)

    def test_default_rules_cover_explainers(self):
        node = encode(self._explainer(), default_rules())
        assert BLOB_KEY in node
        assert isinstance(decode(node, default_rules()), LimeTabularExplainer)


class TestRuleScoping:
    """The DataSchema rule must claim schema nodes only.

    It matched every class node once (`is_class_node`), which meant decoding any
    other class node — an EndStep, say — ran the schema decoder and failed.
    """

    def test_other_class_nodes_decode_with_default_rules(self):
        from ipso.serial.plan import default_rules

        node = encode(StartStep(title="Start", next_step=EndStep(title="End")), default_rules())
        rebuilt = decode(node, default_rules())

        assert isinstance(rebuilt, StartStep)
        assert isinstance(rebuilt.next_step, EndStep)
