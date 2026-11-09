"""Tests for naming importable objects in a plan — ipso.serial.references.

EASUL's declarative objects hold callables and classes (an `OperatorFactor`'s
operator, a visual's theme), so a plan has to name them rather than pickle them.
"""

import json
import operator
from collections import OrderedDict

import pytest

from ipso.serial import UnserialisableError, decode, encode
from ipso.serial.plan import default_rules
from ipso.serial.references import CLASS_KEY, FUNCTION_KEY


class TestFunctionReferences:
    def test_names_a_builtin_by_its_public_module(self):
        node = encode(operator.eq, default_rules())
        assert node == {FUNCTION_KEY: "operator.eq"}

    def test_round_trips_the_function_itself(self):
        node = json.loads(json.dumps(encode(operator.gt, default_rules())))
        assert decode(node, default_rules()) is operator.gt

    def test_lambdas_fail_loudly(self):
        with pytest.raises(UnserialisableError, match="module-level"):
            encode(lambda value: value, default_rules())


class TestClassReferences:
    def test_names_the_class(self):
        node = encode(OrderedDict, default_rules())
        assert node == {CLASS_KEY: "collections.OrderedDict"}

    def test_round_trips_the_class_itself(self):
        node = json.loads(json.dumps(encode(OrderedDict, default_rules())))
        assert decode(node, default_rules()) is OrderedDict
