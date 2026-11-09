"""Whole-plan round-trip: a trained model and visual/UI elements in one Plan.

Uses EASUL's own diabetes example dataset. The acceptance criteria are
structural (references preserved by identity, not duplicated), representational
(non-declarative values become external markers), and behavioural (the
round-tripped model predicts identically).
"""

import logging

import numpy as np
import pytest
from easul.algorithm import ClassifierAlgorithm
from easul.decision import BinaryDecision
from easul.plan import Plan
from easul.source import ConstantSource
from easul.step import AlgorithmStep, EndStep, StartStep, VisualStep
from easul.tests.example import load_diabetes
from easul.visual.element.container import HorizContainer
from easul.visual.element.overall import Accuracy, RocCurve
from easul.visual.visual import Visual
from sklearn.linear_model import LogisticRegression

from ipso.serial import standard_rules
from ipso.serial.easul import easul_rules
from ipso.serial.external import ExternalEntity
from ipso.serial.plan import (
    decode_plan,
    encode_plan,
    external_payloads,
    plan_from_json,
    plan_to_json,
)
from ipso.serial.sklearn import sklearn_rules
from ipso.serial.visual import visual_rules

RULES = (*sklearn_rules(), *easul_rules(), *visual_rules(), *standard_rules())

PATIENT = {name: 0.1 for name in
           ("age", "sex", "bmi", "bp", "s1", "s2", "s3", "s4", "s5", "s6")}
SAMPLE = np.array([[0.03, 0.05, 0.06, 0.02, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5]])


def _trained_algorithm():
    dataset = load_diabetes(raw=True, as_classifier=True)
    train, _ = dataset.train_test_split(train_size=0.75)
    algorithm = ClassifierAlgorithm(
        title="Diabetes progression",
        model=LogisticRegression(max_iter=5000),
        schema=dataset.schema,
    )
    algorithm.fit(train)
    return algorithm, dataset.schema


def _build_plan():
    algorithm, schema = _trained_algorithm()
    plan = Plan(title="diabetes")

    plan.add_step("high", EndStep(title="High risk"))
    plan.add_step("low", EndStep(title="Low risk"))
    plan.add_source("patient", ConstantSource(title="Patient", data=PATIENT))
    plan.add_schema("diabetes", schema)
    plan.add_algorithm("progression", algorithm)
    plan.add_visual("performance", Visual(
        title="Performance",
        elements=[RocCurve(name="roc", title="ROC curve")],
        algorithm=plan.get_algorithm("progression"),
    ))
    plan.add_step("assess", AlgorithmStep(
        title="Assess progression",
        algorithm=plan.get_algorithm("progression"),
        source=plan.get_source("patient"),
        decision=BinaryDecision(true_step=plan.get_step("high"),
                                false_step=plan.get_step("low")),
    ))
    plan.add_step("show", VisualStep(title="Show performance",
                                     visual=plan.get_visual("performance")))
    plan.add_step("admission", StartStep(title="Admission",
                                         next_step=plan.get_step("assess")))
    return plan


@pytest.fixture(scope="module")
def encoded():
    plan = _build_plan()
    return plan, encode_plan(plan, RULES)


@pytest.fixture(scope="module")
def restored(encoded):
    plan, structure = encoded
    return plan, decode_plan(structure, "diabetes", RULES)


class TestPlanRoundTrip:
    def test_returns_a_plan(self, restored):
        _, rebuilt = restored
        assert isinstance(rebuilt, Plan)

    def test_steps_are_preserved(self, restored):
        plan, rebuilt = restored
        assert set(rebuilt.steps) == set(plan.steps)

    def test_step_references_are_by_identity(self, restored):
        _, rebuilt = restored
        assert rebuilt.steps["admission"].next_step is rebuilt.steps["assess"]

    def test_algorithm_and_source_references_are_by_identity(self, restored):
        _, rebuilt = restored
        assess = rebuilt.steps["assess"]
        assert assess.algorithm is rebuilt.algorithms["progression"]
        assert assess.source is rebuilt.sources["patient"]
        assert assess.decision.true_step is rebuilt.steps["high"]

    def test_visual_is_preserved_and_referenced(self, restored):
        _, rebuilt = restored
        assert isinstance(rebuilt.visuals["performance"], Visual)
        assert rebuilt.steps["show"].visual is rebuilt.visuals["performance"]
        assert isinstance(rebuilt.visuals["performance"].elements[0], RocCurve)

    def test_visual_elements_keep_their_names(self, restored):
        """Elements sit in a sequence, not in a catalog keyed by name.

        Their position must not become their name: the legacy builder treats every
        mapping key as the object's name, and a list index is only a position.
        """
        _, rebuilt = restored
        assert [element.name for element in rebuilt.visuals["performance"].elements] == ["roc"]

    def test_model_predicts_identically(self, restored):
        plan, rebuilt = restored
        original = plan.algorithms["progression"].model
        loaded = rebuilt.algorithms["progression"].model
        assert isinstance(loaded, LogisticRegression)
        assert np.array_equal(loaded.predict(SAMPLE), original.predict(SAMPLE))


class TestExternalMarkers:
    def test_non_declarative_value_is_an_external_marker(self, encoded):
        _, structure = encoded
        marker = structure["algorithms"]["progression"]["model"]
        assert isinstance(marker, ExternalEntity)
        assert marker.path == "algorithms/progression.json"
        assert marker.payload["framework"] == "sklearn"

    def test_declarative_values_are_not_externalised(self, encoded):
        _, structure = encoded
        assert structure["schemas"]["diabetes"]["is"] == "easul.data.DataSchema"

    def test_json_references_but_does_not_embed_the_artefact(self, encoded):
        _, structure = encoded
        text = plan_to_json(structure)
        assert '"__external__": "algorithms/progression.json"' in text
        assert "skops" not in text
        # the model's encoded payload is not inlined
        assert structure["algorithms"]["progression"]["model"].payload["data"] not in text

    def test_payloads_are_collected_by_path(self, encoded):
        _, structure = encoded
        payloads = external_payloads(structure)
        assert set(payloads) == {"algorithms/progression.json",
                                 "visuals/performance.json"}

    def test_round_trip_through_json_with_a_loader(self, encoded):
        plan, structure = encoded
        payloads = external_payloads(structure)
        reparsed = plan_from_json(plan_to_json(structure))
        rebuilt = decode_plan(reparsed, "diabetes", RULES, load=payloads.__getitem__)
        assert np.array_equal(
            rebuilt.algorithms["progression"].model.predict(SAMPLE),
            plan.algorithms["progression"].model.predict(SAMPLE),
        )

    def test_json_round_trip_restores_schema_option_keys(self, encoded):
        # JSON stringifies mapping keys. EASUL's builder instantiates the
        # embedded nodes itself, so the codec's DataSchema rule — which restores
        # them — never sees them; without this, the reloaded schema rejects a
        # patient value such as ``sex=2``.
        plan, structure = encoded
        payloads = external_payloads(structure)
        reparsed = plan_from_json(plan_to_json(structure))
        rebuilt = decode_plan(reparsed, "diabetes", RULES, load=payloads.__getitem__)

        options = rebuilt.algorithms["progression"].schema.data["sex"]["options"]
        assert {type(key).__name__ for key in options} == {"int"}
        assert rebuilt.schemas["diabetes"].data["sex"]["options"] == plan.schemas["diabetes"].data["sex"]["options"]


class TestElementNames:
    """Element names are identifiers when a visual renders, so repeats are reported."""

    def test_a_repeated_element_name_is_reported(self, caplog):
        plan = Plan(title="duplicates")
        plan.add_visual("performance", Visual(title="Performance", elements=[
            RocCurve(name="same", title="first"),
            RocCurve(name="same", title="second"),
        ]))

        with caplog.at_level(logging.WARNING):
            encode_plan(plan, RULES)

        assert "Visual 'performance'" in caplog.text
        assert "sharing a name (same)" in caplog.text

    def test_distinct_names_including_nested_elements_are_not_reported(self, caplog):
        plan = Plan(title="distinct")
        plan.add_visual("performance", Visual(title="Performance", elements=[
            RocCurve(name="roc", title="ROC"),
            HorizContainer(name="metrics", title="Metrics", elements=[
                Accuracy(name="accuracy", title="Accuracy"),
            ]),
        ]))

        with caplog.at_level(logging.WARNING):
            encode_plan(plan, RULES)

        assert "sharing a name" not in caplog.text
