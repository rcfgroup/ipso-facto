"""Record what a plan produces for the cohort — predictions and explanations.

`04_generate_package_evidence.py` calls this twice: in the current environment, and
through `ipso.run`, which rebuilds the environment the package records — its Python
version and pinned dependencies — and runs this there. `03_generate_raw_evidence.py`
calls it once, in the current environment: the ground truth is what the plan produces
here.

One script, because the modes differ only in where the algorithms come from:

    record_evidence.py raw     <output-template> [explainer.pickle]
    record_evidence.py package <output-template>

A package carries its own explainer; the raw plan is given one, because the explainer
is fitted on a reference cohort this repository does not distribute (see
`build_explainer.py`). Without an explainer the plan still records its predictions.

The output template is filled in with ``{kind}`` (``evidence`` for the predictions,
``explanation`` for the explanations, ``measures`` for the performance measures a
package's visual metadata stores), ``{host}``, ``{version}`` and ``{environment}``
— the last from ``IPSO_ENVIRONMENT``, so the two recordings of one package can be told
apart. Relative paths are taken relative to this script's directory, which holds the
cohort (``data/synthetic.csv``).

Explanations are for the first few patients, with the explainer's random state seeded
per patient: LIME samples randomly, so the seed is what makes a recording reproducible.
"""

from __future__ import annotations

import os
import platform
import sys
from pathlib import Path

import pandas as pd

from ipso.runner import ENVIRONMENT_ENV, PACKAGE_ENV

HERE = Path(__file__).parent
COHORT = HERE / "data" / "synthetic.csv"

#: Output path suffix for evidence recorded in an environment the package records.
RECORDED_ENVIRONMENT = "_package-env"

#: Patients to explain, counted from the start of the cohort. LIME costs a surrogate
#: fit per patient, so a handful is enough to show the explainer came through intact.
EXPLAINED_PATIENTS = 5

#: The explainer's random state before each explanation, so a recording is repeatable.
SEED = 1234

#: Metadata keys that are not scalar measures: the explainer blob, the ROC arrays and
#: the algorithm digest (stored at build, restored on load — see packages/verify.py).
NON_SCALAR_METADATA = ("lime_explainer", "fpr", "tpr", "algorithm_digest")


def load_explainer(path) -> object:
    """A saved explainer — cloudpickle, since LIME's kernel is a closure."""
    import cloudpickle

    return cloudpickle.loads(Path(path).read_bytes())


def plan_and_explainer(mode: str):
    """``(plan, explainer)`` for ``mode``, with the plan's algorithms attached."""
    if mode == "raw":
        from ipso.example import build_plan, load_cap_model
        from ipso.plan import register_step_components

        plan = build_plan(load_cap_model())
        # The plan keeps its components on its steps until it is saved; catalogue
        # them here so the measures its visuals computed are recorded too.
        register_step_components(plan)
        return plan, plan.steps["mortality"].visual.metadata["lime_explainer"]

    if mode == "package":
        import ipso

        package = os.environ.get(PACKAGE_ENV)
        if not package:
            # Not run by ipso.run, so record the package in this repository's examples.
            from ipso.example import CAP_PKG_FILENAME

            package = CAP_PKG_FILENAME

        plan = ipso.load(package).plan
        visual = plan.visuals.get("mortality")
        return plan, visual.metadata.get("lime_explainer") if visual else None

    raise SystemExit(f"unknown mode {mode!r}: expected 'raw' or 'package'")


def algorithms(plan, mode: str):
    """The CURB65 and mortality algorithms, whichever way ``plan`` holds them."""
    if mode == "raw":
        # The plan as built: algorithms are attached to their steps until it is saved.
        return plan.steps["curb65"].algorithm, plan.steps["mortality"].algorithm
    return plan.algorithms["curb65"], plan.algorithms["mortality"]


def predictions(curb65, mortality, cohort: pd.DataFrame) -> pd.DataFrame:
    """What the algorithms make of each patient."""
    evidence = []
    for _, row in cohort.iterrows():
        patient = row.to_dict()
        curb65_result = curb65.single_result(patient)
        mortality_result = mortality.single_result(patient)

        patient["curb65_result"] = curb65_result.value
        patient["mort_result"] = mortality_result.value
        patient["mort_probability"] = mortality_result.probabilities[1].probability

        evidence.append(patient)
    return pd.DataFrame(evidence)


def explanations(algorithm, explainer, cohort: pd.DataFrame) -> pd.DataFrame:
    """The explainer's weight for each feature, for the first patients."""
    records = []
    for patient, row in cohort.head(EXPLAINED_PATIENTS).iterrows():
        values = algorithm.create_input_dataset(row.to_dict()).X

        explainer.random_state.seed(SEED)
        explanation = explainer.explain_instance(values[0], algorithm.model.predict_proba)

        for feature, weight in sorted(explanation.as_list()):
            records.append({"patient": patient, "feature": feature, "weight": weight})
    return pd.DataFrame(records, columns=["patient", "feature", "weight"])


def measures(plan) -> pd.DataFrame:
    """The scalar measures each visual's metadata stores, one row per measure.

    Recorded rather than recomputed: they are package content, so a recording shows
    whether loading restored them, not whether the model still scores the same.
    """
    records = []
    for name, visual in plan.visuals.items():
        for measure, value in visual.metadata.items():
            if measure in NON_SCALAR_METADATA:
                continue
            records.append({"visual": name, "measure": measure, "value": value})
    return pd.DataFrame(records, columns=["visual", "measure", "value"])


def output_path(template: str, kind: str) -> Path:
    """The output path, filled in from the environment producing the evidence.

    A relative template is taken relative to this script's directory — the cohort's
    directory — so a recording lands beside the cohort whatever the working directory.
    """
    version = "_".join(str(part) for part in sys.version_info[:3])
    environment = RECORDED_ENVIRONMENT if os.environ.get(ENVIRONMENT_ENV) else ""
    path = Path(
        template.format(kind=kind, host=platform.node(), version=version,
                        environment=environment)
    )
    return path if path.is_absolute() else HERE / path


def main(mode: str, template: str) -> int:
    plan, explainer = plan_and_explainer(mode)
    curb65, mortality = algorithms(plan, mode)
    cohort = pd.read_csv(COHORT)

    evidence_path = output_path(template, "evidence")
    evidence = predictions(curb65, mortality, cohort)
    evidence.to_csv(evidence_path)
    print(f"{mode}: recorded {len(evidence)} rows to {evidence_path}")

    stored = measures(plan)
    if not stored.empty:
        measures_path = output_path(template, "measures")
        stored.to_csv(measures_path, index=False)
        print(f"{mode}: recorded {len(stored)} measures to {measures_path}")

    if explainer is None:
        print(f"{mode}: no explainer in the plan — predictions recorded, nothing explained")
        return 0

    explanation_path = output_path(template, "explanation")
    explanation = explanations(mortality, explainer, cohort)
    explanation.to_csv(explanation_path, index=False)
    print(f"{mode}: recorded {len(explanation)} explanations to {explanation_path}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        raise SystemExit(
            "usage: record_evidence.py <raw|package> <output-template> [explainer.pickle]")
    sys.exit(main(*sys.argv[1:]))
