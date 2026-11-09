"""Tests for plan normalisation — ``register_step_components``.

A step already owns its source, algorithm and visual, so a researcher should not
have to register them on the plan by hand. Registration matters because ipso's
serialiser references catalogued entities by name.
"""

from easul.decision import BinaryDecision
from easul.plan import Plan
from easul.source import ConstantSource
from easul.step import AlgorithmStep, EndStep

from ipso.plan import register_step_components


class Component:
    """Stand-in for an algorithm or visual — anything a step can own."""

    def __init__(self, title="component"):
        self.title = title


def _plan_with_unregistered_components():
    source = ConstantSource(title="Patient", data={})
    algorithm = Component("algorithm")
    visual = Component("visual")
    plan = Plan(title="diabetes")
    plan.add_step("high", EndStep(title="High"))
    plan.add_step("assess", AlgorithmStep(
        title="Assess",
        algorithm=algorithm,
        source=source,
        visual=visual,
        decision=BinaryDecision(true_step=plan.get_step("high"),
                                false_step=plan.get_step("high")),
    ))
    return plan, source, algorithm, visual


def test_registers_each_step_component_under_the_step_name():
    plan, source, algorithm, visual = _plan_with_unregistered_components()

    register_step_components(plan)

    assert plan.sources["assess"] is source
    assert plan.algorithms["assess"] is algorithm
    assert plan.visuals["assess"] is visual


def test_steps_without_components_are_left_alone():
    plan = Plan(title="t")
    plan.add_step("end", EndStep(title="End"))

    register_step_components(plan)

    assert list(plan.sources) == []
    assert list(plan.algorithms) == []
    assert list(plan.visuals) == []


def test_already_catalogued_components_are_not_duplicated():
    plan, _, algorithm, _ = _plan_with_unregistered_components()
    plan.add_algorithm("progression", algorithm)

    register_step_components(plan)

    assert list(plan.algorithms) == ["progression"]
    assert plan.algorithms["progression"] is algorithm


def test_a_changed_component_replaces_the_catalogued_one():
    plan, _, algorithm, _ = _plan_with_unregistered_components()
    plan.add_algorithm("assess", Component("old"))

    register_step_components(plan)

    assert plan.algorithms["assess"] is algorithm


def test_registration_is_idempotent():
    plan, source, algorithm, visual = _plan_with_unregistered_components()

    register_step_components(plan)
    register_step_components(plan)

    assert list(plan.sources) == ["assess"]
    assert list(plan.algorithms) == ["assess"]
    assert list(plan.visuals) == ["assess"]


def test_returns_the_plan():
    plan, _, _, _ = _plan_with_unregistered_components()
    assert register_step_components(plan) is plan


def test_replacing_an_algorithm_repoints_its_visual():
    plan, _, algorithm, visual = _plan_with_unregistered_components()
    visual.algorithm = algorithm
    register_step_components(plan)

    replacement = Component("replacement")
    plan.steps["assess"].algorithm = replacement
    register_step_components(plan)

    assert plan.algorithms["assess"] is replacement
    assert visual.algorithm is replacement
