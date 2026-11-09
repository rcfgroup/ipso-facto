"""Tests for the vendored EASUL plan builder (ipso.workflow)."""

import pytest

from easul.plan import Plan
from easul.step import StartStep, EndStep
from easul.util import create_package_class

from ipso.workflow.init import instantiate_tree, TreeGenerator, ClassDefinition, Placeholder
from ipso.workflow.builder import DataPlanBuilder


# ---------------------------------------------------------------------------
# TreeGenerator / instantiate_tree
# ---------------------------------------------------------------------------

class TestTreeGenerator:
    def test_plain_dict_returns_dict(self):
        tg = TreeGenerator()
        result = tg.create({"title": "hello"})
        assert result.tree == {"title": "hello"}

    def test_class_dict_returns_class_definition(self):
        tg = TreeGenerator()
        result = tg.create({"myplan": {"is": "easul.step.EndStep", "title": "End"}})
        assert isinstance(result.tree["myplan"], ClassDefinition)
        assert result.tree["myplan"].class_name == "easul.step.EndStep"

    def test_dollar_string_becomes_placeholder(self):
        tg = TreeGenerator()
        result = tg.create({"next_step": "$steps.end"})
        assert isinstance(result.tree["next_step"], Placeholder)
        assert result.tree["next_step"].key == "steps.end"

    def test_nested_class_dict(self):
        tg = TreeGenerator()
        result = tg.create({
            "myplan": {
                "is": "easul.step.StartStep",
                "title": "Start",
                "next_step": {"is": "easul.step.EndStep", "title": "End"},
            }
        })
        assert isinstance(result.tree["myplan"], ClassDefinition)
        assert isinstance(result.tree["myplan"].kwargs["next_step"], ClassDefinition)

    def test_list_is_processed_recursively(self):
        tg = TreeGenerator()
        result = tg.create([{"is": "easul.step.EndStep", "title": "E1"},
                             {"is": "easul.step.EndStep", "title": "E2"}])
        assert all(isinstance(x, ClassDefinition) for x in result.tree)

    def test_lookup_populated(self):
        tg = TreeGenerator()
        result = tg.create({
            "myplan": {
                "steps": {"end": {"is": "easul.step.EndStep", "title": "End"}}
            }
        })
        # Lookup keys are relative to the plan — no plan-name prefix
        assert "steps.end" in result.lookup
        assert "myplan" not in result.lookup


class TestInstantiateTree:
    def test_simple_instantiation(self):
        tg = TreeGenerator()
        tree_def = tg.create({"end": {"is": "easul.step.EndStep", "title": "My end"}})
        result = instantiate_tree(tree_def)
        assert isinstance(result["end"], EndStep)
        assert result["end"].title == "My end"

    def test_forward_reference_resolved(self):
        tg = TreeGenerator()
        # start references end which appears after it — no plan-name prefix needed
        tree_def = tg.create({
            "myplan": {
                "is": "easul.plan.Plan",
                "title": "Test",
                "steps": {
                    "start": {"is": "easul.step.StartStep", "title": "Start",
                              "next_step": "$steps.end"},
                    "end":   {"is": "easul.step.EndStep",   "title": "End"},
                },
                "sources": {}, "algorithms": {}, "schemas": {}, "visuals": {}, "states": {},
            }
        })
        result = instantiate_tree(tree_def)
        plan = result["myplan"]
        assert isinstance(plan.steps["start"], StartStep)
        assert isinstance(plan.steps["start"].next_step, EndStep)

    def test_unknown_placeholder_raises(self):
        tg = TreeGenerator()
        tree_def = tg.create({
            "myplan": {
                "is": "easul.plan.Plan",
                "title": "Test",
                "steps": {
                    "start": {"is": "easul.step.StartStep", "title": "Start",
                              "next_step": "$steps.nonexistent"},
                },
                "sources": {}, "algorithms": {}, "schemas": {}, "visuals": {}, "states": {},
            }
        })
        with pytest.raises((KeyError, ValueError)):
            instantiate_tree(tree_def)


# ---------------------------------------------------------------------------
# create_package_class (easul util)
# ---------------------------------------------------------------------------

class TestCreatePackageClass:
    def test_creates_instance(self):
        result = create_package_class("easul.step.EndStep")(**{"title": "test"})
        assert isinstance(result, EndStep)
        assert result.title == "test"

    def test_unknown_class_raises(self):
        with pytest.raises((ModuleNotFoundError, AttributeError, TypeError)):
            create_package_class("easul.step.NonExistentStep")()

    def test_missing_required_param_raises(self):
        with pytest.raises(TypeError):
            create_package_class("easul.step.EndStep")()  # title is required


# ---------------------------------------------------------------------------
# DataPlanBuilder — dict → plans
# ---------------------------------------------------------------------------

PLAN_STRUCTURE = {
    "test_plan": {
        "is": "easul.plan.Plan",
        "title": "Test Plan",
        "steps": {
            "end": {"is": "easul.step.EndStep", "title": "End"},
            "start": {"is": "easul.step.StartStep", "title": "Start",
                      "next_step": "$steps.end"},
        },
        "sources": {}, "algorithms": {}, "schemas": {}, "visuals": {}, "states": {},
    }
}


class TestDataPlanBuilder:
    def test_builds_plan_from_dict(self):
        plans = DataPlanBuilder(structure=PLAN_STRUCTURE).build_plans()
        assert isinstance(plans["test_plan"], Plan)

    def test_steps_instantiated_and_named(self):
        plan = DataPlanBuilder(structure=PLAN_STRUCTURE).build_plans()["test_plan"]
        assert isinstance(plan.steps["start"], StartStep)
        assert isinstance(plan.steps["end"], EndStep)
        assert plan.steps["start"].name == "start"
        assert plan.steps["end"].name == "end"

    def test_step_reference_resolved_by_identity(self):
        plan = DataPlanBuilder(structure=PLAN_STRUCTURE).build_plans()["test_plan"]
        assert plan.steps["start"].next_step is plan.steps["end"]

    def test_forward_reference_resolved(self):
        structure = {"p": {**PLAN_STRUCTURE["test_plan"], "steps": {
            "start": {"is": "easul.step.StartStep", "title": "Start",
                      "next_step": "$steps.end"},
            "end": {"is": "easul.step.EndStep", "title": "End"},
        }}}
        plan = DataPlanBuilder(structure=structure).build_plans()["p"]
        assert plan.steps["start"].next_step is plan.steps["end"]
