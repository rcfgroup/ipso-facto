"""EASUL plan enhancement to handle entity references when creating packages.

Algorithms, sources and visuals are stored in plan catalogs, and EASUL uses these
entities when a plan is serialised. But steps which do not use the catalogs, need to have
these moved into a catalog so that can be stored correctly in the final package.
"""

from __future__ import annotations

import logging

from easul.plan import Plan

LOG = logging.getLogger(__name__)

#: Step attribute -> plan catalog holding components of that kind.
COMPONENTS = (
    ("source", "sources"),
    ("algorithm", "algorithms"),
    ("visual", "visuals"),
)


def register_step_components(plan: Plan) -> Plan:
    """Work through sources, algorithms and visual components in the plan steps.

    Components are named after the step they are contained in, and this ensures the plan serialises
    them as separate components, referenced by name, instead of embedding them into
    the steps.

    Cataloguing only occurs once for each component (e.g. components already catalogued under the same name are ignored).
    """
    for name, step in list(plan.steps.items()):
        previous = plan.algorithms.get(name)
        for attribute, catalog_name in COMPONENTS:
            _register(plan, catalog_name, name, getattr(step, attribute, None))

        algorithm = getattr(step, "algorithm", None)
        if previous is not None and algorithm is not None and previous is not algorithm:
            _repoint_algorithm(plan, name, previous, algorithm)
    return plan


def _repoint_algorithm(plan: Plan, name: str, previous, replacement) -> None:
    """Point the step's visual at the replacement algorithm, not the old one."""
    visuals = list(plan.visuals.values())
    step = plan.steps.get(name)
    if step is not None and getattr(step, "visual", None) is not None:
        visuals.append(step.visual)

    for visual in visuals:
        if getattr(visual, "algorithm", None) is not previous:
            continue

        visual.algorithm = replacement
        LOG.info("Re-pointed visual %r to the replaced algorithm", getattr(visual, "title", None))

        metadata = getattr(visual, "metadata", None)
        if metadata:
            reset = getattr(metadata, "reset", None)
            if callable(reset):
                reset()
            else:
                metadata.clear()
            LOG.warning(
                "Metadata for visual %r was calculated from the previous algorithm "
                "and has been removed", getattr(visual, "title", None))


def _register(plan: Plan, catalog_name: str, name: str, component) -> None:
    """Add individual step ``component`` to ``catalog_name`` as ``name`` unless already present."""
    if component is None:
        return

    catalog = getattr(plan, catalog_name)
    if name in catalog:
        if catalog[name] is not component:
            # The step owns its components, so a replacement replaces what the
            # catalog holds; otherwise the package would carry both.
            LOG.info(
                "Replacing the %s catalogued for step '%s'",
                catalog_name[:-1], name,
            )
            catalog[name] = component
        return

    if any(existing is component for existing in catalog.values()):
        return

    catalog[name] = component
