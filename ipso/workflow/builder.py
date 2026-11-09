"""Plan builder produces EASUL plans from a Python data structure.
The structure is the dict form produced by the package, with ``is`` class
signifiers, ``$`` references, and plain params.

Usage:
    plans = DataPlanBuilder(structure=my_dict).build_plans()

Returns a dict mapping plan name -> Plan instance.
"""

from abc import abstractmethod
from dataclasses import dataclass, field

from .init import TreeGenerator, instantiate_tree


class PlanBuilder:
    """Three-phase builder:

      1. ``_get_plan_structure()`` -> raw Python dict
      2. ``_instantiate_plans()``  -> compile pass (TreeGenerator + instantiate_tree)
      3. ``_finalise_plans()``     -> assign step names from dict keys
    """

    def build_plans(self):
        structure = self._get_plan_structure()
        plans = self._instantiate_plans(structure)
        return self._finalise_plans(plans)

    @abstractmethod
    def _get_plan_structure(self):
        pass

    def _instantiate_plans(self, structure):
        tree_def = TreeGenerator().create(structure)
        return instantiate_tree(tree_def)

    def _finalise_plans(self, plans):
        for plan_name, plan in plans.items():
            if plan_name == "config":
                continue
            for name, step in plan.steps.items():
                step.name = name
        return plans


@dataclass
class DataPlanBuilder(PlanBuilder):
    """Build plans from a pre-built Python dict."""

    structure: dict = field()

    def _get_plan_structure(self):
        return self.structure
