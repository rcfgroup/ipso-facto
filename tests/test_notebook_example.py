"""End-to-end test mirroring examples/diabetes/diabetes_package.ipynb.

Builds the same package — a trained model, a metrics visual, a LIME visual and a
runnable plan — then exercises save/load, simulate and visualise. Components are
attached to their steps only, and the default rules are used throughout: neither
the plan's catalogs nor the codec's rules need declaring.
"""

import json
import zipfile

import numpy as np
import pytest
from easul.algorithm import ClassifierAlgorithm
from easul.decision import BinaryDecision
from easul.plan import Plan
from easul.source import ConstantSource
from easul.step import AlgorithmStep, EndStep, StartStep, VisualStep
from easul.tests.example import load_diabetes
from easul.visual.element.container import HorizContainer
from easul.visual.element.overall import (Accuracy, Matthews, Npp, Ppp, RocCurve,
                                          Sensitivity, Specificity)
from easul.visual.element.prediction import LimeTablePlot
from easul.visual.render import PlainRenderer
from lime.lime_tabular import LimeTabularExplainer
from sklearn.linear_model import LogisticRegression

import ipso
from easul.visual import DatasetMetadata, Visual

PATIENT = {"age": 59, "sex": 2, "bmi": 32.1, "bp": 101.0, "s1": 157.0,
           "s2": 93.2, "s3": 38.0, "s4": 4.0, "s5": 4.8598, "s6": 87.0}
SAMPLE = np.array([[0.03, 0.05, 0.06, 0.02, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5]])


class _Recorder(PlainRenderer):
    def __init__(self):
        super().__init__()
        self.created = []

    def create(self, *args, **kwargs):
        self.created.append((args, kwargs))
        return super().create(*args, **kwargs)


@pytest.fixture(scope="module")
def example(tmp_path_factory):
    dataset = load_diabetes(raw=True, as_classifier=True)
    train, test = dataset.train_test_split(train_size=0.75)

    algorithm = ClassifierAlgorithm(
        title="Diabetes progression",
        model=LogisticRegression(max_iter=5000),
        schema=dataset.schema,
    )
    algorithm.fit(train)
    visual = Visual(
        title="Performance",
        algorithm=algorithm,
        metadata=DatasetMetadata(test),
        elements=[
            RocCurve(name="roc", title="ROC curve"),
            HorizContainer(name="hc", title="Metrics", elements=[
                Accuracy(name="accuracy", title="Accuracy", round_dp=1),
                Sensitivity(name="sensitivity", title="Sensitivity", round_dp=1),
                Specificity(name="specificity", title="Specificity", round_dp=1),
                Ppp(name="ppp", title="PPV", round_dp=1),
                Npp(name="npp", title="NPV", round_dp=1),
                Matthews(name="matthews", title="Matthews correlation", round_dp=1),
            ]),
        ],
    )
    explain_visual = Visual(
        title="Explanation",
        algorithm=algorithm,
        metadata=DatasetMetadata(test),
        elements=[LimeTablePlot()],
    )

    plan = Plan(title="diabetes")
    plan.add_step("high", EndStep(title="High progression risk"))
    plan.add_step("low", EndStep(title="Low progression risk"))
    plan.add_step("assess", AlgorithmStep(
        title="Assess progression",
        algorithm=algorithm,
        source=ConstantSource(title="Patient", data={}),
        visual=explain_visual,
        decision=BinaryDecision(true_step=plan.get_step("high"),
                                false_step=plan.get_step("low")),
    ))
    plan.add_step("admission", StartStep(title="Admission",
                                         next_step=plan.get_step("assess")))
    plan.add_step("metrics", VisualStep(title="Model metrics", visual=visual))

    package = ipso.new("diabetes", description="Diabetes demo")
    package.plan = plan
    out = package.save(tmp_path_factory.mktemp("example") / "diabetes_package.zip")
    return package, out


def test_crate_contains_plan_and_artefacts(example):
    _, out = example
    entries = zipfile.ZipFile(out).namelist()
    assert "core/plan.json" in entries
    # Registered automatically, under the name of the step that owns them.
    assert "algorithms/assess.json" in entries
    assert "visuals/assess.json" in entries
    assert "visuals/metrics.json" in entries


def test_plan_json_references_external_artefacts(example):
    _, out = example
    text = zipfile.ZipFile(out).read("core/plan.json").decode()
    assert '"__external__": "algorithms/assess.json"' in text
    assert '"__external__": "visuals/assess.json"' in text
    assert '"__external__": "visuals/metrics.json"' in text


def test_loaded_package_reproduces_the_model_and_explainer(example):
    package, out = example
    loaded = ipso.load(out)
    model = loaded.plan.algorithms["assess"].model
    assert np.array_equal(model.predict(SAMPLE),
                          package.plan.algorithms["assess"].model.predict(SAMPLE))
    assert isinstance(loaded.plan.visuals["assess"].metadata["lime_explainer"],
                      LimeTabularExplainer)
    assert loaded.plan.visuals["assess"].algorithm is loaded.plan.algorithms["assess"]


def test_simulate_returns_the_journey(example):
    package, _ = example
    steps, _states = package.simulate(data={"assess": PATIENT})
    statuses = {step["name"]: step["status"] for step in steps}
    assert statuses["assess"] == "COMPLETE"
    assert statuses.get("high") == "COMPLETE" or statuses.get("low") == "COMPLETE"


def test_simulate_step_decision_as_data(example):
    package, _ = example
    decision = package.simulate(step="assess", data={"assess": PATIENT}, as_data=True)
    assert decision["outcome_step"] == "assess"
    assert decision["next_step"] in {"high", "low"}
    assert "probabilities" in decision["result"]


def test_simulations_are_independent(example):
    """EASUL re-points step sources in place; a later run must still get data."""
    package, _ = example
    package.simulate(data={"assess": PATIENT})
    steps, _states = package.simulate(data={"assess": PATIENT})
    statuses = {step["name"]: step["status"] for step in steps}
    assert statuses["assess"] == "COMPLETE"


def test_simulation_data_does_not_leak_into_the_saved_plan(example, tmp_path):
    package, _ = example
    package.simulate(data={"assess": {**PATIENT, "bmi": 12345.678}})

    out = package.save(tmp_path / "after_simulation.zip")
    text = zipfile.ZipFile(out).read("core/plan.json").decode()

    assert "12345.678" not in text
    assert json.loads(text)["steps"]["assess"]["source"] == "$sources.assess"


def test_loaded_metadata_carries_model_metrics(example):
    _, out = example
    loaded = ipso.load(out)
    metrics = loaded.plan.visuals["metrics"].metadata
    assert metrics["roc_auc"] > 0.5
    assert isinstance(metrics["fpr"], np.ndarray)
    assert len(metrics["fpr"]) == len(metrics["tpr"]) > 0
    assert {"accuracy", "sensitivity", "specificity"} <= set(metrics)


def test_loaded_explainer_explains_a_new_row(example):
    _, out = example
    loaded = ipso.load(out)
    explainer = loaded.plan.visuals["assess"].metadata["lime_explainer"]
    predict = loaded.plan.algorithms["assess"].model.predict_proba
    features = ["age", "sex", "bmi", "bp", "s1", "s2", "s3", "s4", "s5", "s6"]
    row = np.array([[PATIENT[name] for name in features]])

    explanation = explainer.explain_instance(row[0], predict, num_features=5)
    assert len(explanation.as_list()) == 5


def test_visualise_renders_the_plan(example):
    package, _ = example
    renderer = _Recorder()
    package.visualise(use_external=True, renderer=renderer)
    assert renderer.created


def test_visualise_step_renders_the_step_visual(example):
    package, _ = example
    renderer = _Recorder()
    package.visualise(step="assess", data={"assess": PATIENT}, renderer=renderer)
    assert renderer.created


def test_visualise_a_model_scoped_step_without_data(example):
    """The notebook renders the metrics step with no input data."""
    package, _ = example
    renderer = _Recorder()
    package.visualise(step="metrics", renderer=renderer)
    assert renderer.created


def test_the_model_artefact_is_readable_coefficients(example):
    """Governance: the simple model is stored as parameters, not a framework blob."""
    _, out = example
    artefact = json.loads(zipfile.ZipFile(out).read("algorithms/assess.json"))

    assert artefact["serializer"] == "coefficients"
    assert artefact["params"]["solver"] == "lbfgs"
    assert "--" not in json.dumps(artefact)  # no base64 payload
    assert "__blob__" not in artefact and "framework" not in artefact
