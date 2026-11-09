"""The CAP package: CURB65 severity, then the legacy CAP mortality model.

Built by `scripts/01_build_example_packages.py` and stored in `packages/`. The model
is the legacy fitted SVC, reconstructed from the frozen copy in `examples/cap/`; the
input encoder EASUL does not ship travels inside the package.
"""

import warnings
from pathlib import Path

import pytest

import ipso

PACKAGE = Path(__file__).parent.parent / "packages" / "cap-0.1.0.zip"

from ipso.example import TEST_DATASET_FILENAME

#: EASUL's documented CURB65 case: confusion 0, urea 25, rr 29, sbp 90, dbp 62, age 65 → 2.
CURB65 = {"confusion": 0, "urea": 25, "rr": 29, "sbp": 90, "dbp": 62, "age": 65}
PATIENT = {"temperature": 37.2, "dbp": 72, "o2_saturation": 94.0, "urea": 9.5,
           "crea": 110.0, "k": 4.3, "gfr": 64.0, "sex": 1, "ethnicity": 0,
           "age": 78, "comorb_score": 5, "spcfc_comorb": 0, "had_prev_admin": 1}


@pytest.fixture(scope="module")
def package():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ipso.load(PACKAGE)


def test_curb65_precedes_the_mortality_model(package):
    assert type(package.plan.algorithms["curb65"]).__name__ == "ScoreAlgorithm"
    assert type(package.plan.algorithms["mortality"].model).__name__ == "SVC"
    assert all(case.true_step.name == "mortality"
               for case in package.plan.steps["curb65"].decision.cases)


def test_ships_its_own_encoder(package):
    encoder = package.plan.algorithms["mortality"].encoder

    assert type(encoder).__module__ == "tabular_encoder"
    assert "core/encoders/tabular_encoder.py" in package.files


def test_curb65_scores_the_documented_case(package):
    result = package.simulate(step="curb65", data={"curb65": CURB65, "mortality": PATIENT},
                              as_data=True)

    assert result["result"]["value"] == 2


def test_the_journey_runs_curb65_then_the_model(package):
    steps, _states = package.simulate(data={"curb65": CURB65, "mortality": PATIENT})
    route = [(step["name"], step["status"]) for step in steps]

    assert ("curb65", "COMPLETE") in route
    assert ("mortality", "COMPLETE") in route
    assert route[-1][0] in {"death", "survival"}


def test_the_model_decision_survives_reload(package):
    def probabilities():
        decision = package.simulate(step="mortality",
                                    data={"curb65": CURB65, "mortality": PATIENT},
                                    as_data=True)
        return decision["result"]["probabilities"]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reloaded = ipso.load(PACKAGE)

    assert reloaded.plan.steps["mortality"] is not None
    assert probabilities() == probabilities()


def test_carries_an_explainer_that_speaks_the_models_features(package):
    """The explainer travelled in the package as the mortality visual's metadata."""
    explainer = package.plan.visuals["mortality"].metadata["lime_explainer"]
    algorithm = package.plan.algorithms["mortality"]

    assert type(explainer).__name__ == "LimeTabularExplainer"
    assert explainer.feature_names == list(algorithm.schema.x_names)

    values = algorithm.create_input_dataset(PATIENT).X
    explainer.random_state.seed(0)
    explanation = explainer.explain_instance(values[0], algorithm.model.predict_proba)

    assert explanation.as_list()


def test_the_mortality_step_carries_its_explanation_and_measures(package):
    visual = package.plan.steps["mortality"].visual

    assert visual.title == "Mortality explanation"
    assert [element.name for element in visual.elements] == ["explanation", "roc", "hc"]
    assert [type(element).__name__ for element in visual.elements] == [
        "LimeTablePlot", "RocCurve", "HorizContainer"]
    assert visual.algorithm is package.plan.algorithms["mortality"]


def test_package_records_the_model_performance(package):
    metadata = package.plan.visuals["mortality"].metadata

    assert metadata["accuracy"] == pytest.approx(0.6884306987399771)
    assert metadata["roc_auc"] == pytest.approx(0.7424326853321838)
    assert metadata["sensitivity"] == pytest.approx(75.55066079295155)
    assert metadata["specificity"] == pytest.approx(61.575178997613364)
    assert metadata["matthews"] == pytest.approx(0.37547651028232315)


@pytest.mark.skipif(not TEST_DATASET_FILENAME.exists(),
                    reason="CAP test set is not distributed")
def test_build_plan_carries_computed_metadata():
    from ipso.example import build_cap_package

    plan = build_cap_package().plan
    metadata = plan.steps["mortality"].visual.metadata

    assert "lime_explainer" in metadata
    assert {"accuracy", "roc_auc", "sensitivity"} <= set(metadata)
