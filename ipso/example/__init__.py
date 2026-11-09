"""Build the example packages — the CAP and diabetes demonstrations.

The CAP package

The plan follows the legacy CAP mortality package
(`~/Projects/legacy-ipso/notebooks/cap_mortality/core/plan.yaml`) and puts the
CURB65 severity rule in front of it, as EASUL's own example algorithm
(`easul.tests.example.curb65_score_algorithm`).

The model is the legacy fitted **SVC** (RBF, `probability=True`, sklearn 1.2.2),
reconstructed from the frozen copy in this directory rather than retrained: its
training cohort is not distributable, and the point is to package an existing model.
The input encoder the model expects is EASUL's missing piece, so it ships *inside
the package* (`tabular_encoder.py` → `core/encoders/tabular_encoder.py`). The LIME
explainer that explains the model's predictions is an *input*: it is fitted on a
reference cohort that is not distributable, so it is built where that cohort lives
and passed in (`scripts/build_explainer.py`, `--explainer`).

Run from the repository root:

    uv run python examples/cap/__init__.py
"""

from __future__ import annotations

import logging
import operator
import sys
from pathlib import Path

from easul.algorithm.predictive import ClassifierAlgorithm
from easul.data import DataSchema, DFDataInput
from easul.decision import BinaryDecision, DecisionCase, SelectCaseDecision
from easul.expression import BetweenExpression, OperatorExpression
from easul.plan import Plan
from easul.source import ConstantSource
from easul.step import AlgorithmStep, EndStep, StartStep, VisualStep
from easul.tests.example import curb65_score_algorithm, load_diabetes
from easul.visual import Visual
from easul.visual.element.container import HorizContainer
from easul.visual.element.overall import (Accuracy, Matthews, Npp,
                                          Ppp, RocCurve, Sensitivity, Specificity)
from easul.visual.element.prediction import LimeTablePlot
from easul.visual.element.score import FactorBars, FactorTable, ScoreValue
from easul.util import load_data
import numpy as np
from sklearn.linear_model import LogisticRegression

import ipso
from easul.visual import DatasetMetadata, Visual as MetadataVisual
import pandas as pd

HERE = Path(__file__).parent
REPOSITORY_PATH = HERE.parent.parent
CAP_PKG_FILENAME = REPOSITORY_PATH / "packages" / "cap-0.1.0.zip"
DIABETES_PKG_FILENAME = REPOSITORY_PATH / "packages" / "diabetes-0.1.0.zip"
TEST_DATASET_FILENAME = REPOSITORY_PATH.parent / "capai_model/test_set_norm.csv"

#: Seeds the train/test split, so rebuilding yields the same model.
DIABETES_SEED = 321
ENCODER_IN_PACKAGE = "core/encoders/tabular_encoder.py"

LOG = logging.getLogger(__name__)

#: The encoder this package ships, by the name the plan refers to it by.
sys.path.insert(0, str(HERE))
from tabular_encoder import TabularEncoder  # noqa: E402


def load_cap_model() -> dict:
    return load_data(REPOSITORY_PATH / "scripts/data" / "cap_model.pkl")

def create_cap_encoder():
    return TabularEncoder(encodings = {
        "temperature": {
          "type": "normalise",
          "mean": 36.890859496771284,
          "std": 0.8159318830236446
        },
        "dbp": {
          "type": "normalise",
          "mean": 72.35727009574704,
          "std": 16.826731859364234
        },
        "o2_saturation": {
          "type": "normalise",
          "mean": 95.52179358717434,
          "std": 3.6309707045961606
        },
        "urea": {
          "type": "normalise",
          "mean": 10.614715950415588,
          "std": 7.672163871184051
        },
        "crea": {
          "type": "normalise",
          "mean": 120.41618460493702,
          "std": 108.69987774770121
        },
        "k": {
          "type": "normalise",
          "mean": 4.347315033705899,
          "std": 0.7647777593496904
        },
        "gfr": {
          "type": "normalise",
          "mean": 62.27642421032034,
          "std": 25.250179099988564
        },
        "ethnicity": {
          "type": "categorical",
          "table": {
            "0": 0.5194859038142621,
            "3": 0.4228187919463087,
            "6": 0.4864864864864865,
            "12": 0.26666666666666666,
            "7": 0.4787234042553192,
            "8": 0.4634146341463415,
            "1": 0.4888888888888889,
            "10": 0.4375,
            "9": 0.5384615384615384,
            "2": 0.2857142857142857,
            "13": 0.3333333333333333,
            "14": 0.3333333333333333,
            "15": 0.0,
            "16": 0.0,
            "11": 0.0,
            "4": 0.0
          }
        },
        "age": {
          "type": "normalise",
          "mean": 76.4933199732799,
          "std": 14.516674357904897
        },
        "comorb_score": {
          "type": "normalise",
          "mean": 5.707748830995324,
          "std": 6.948747509943062
        },
        "spcfc_comorb": {
          "type": "binary"
        },
        "had_prev_admin": {
          "type": "binary"
        }
    })

def create_cap_schema()->DataSchema:
    return DataSchema(schema={
            "temperature": {"type": "number"},
            "dbp": {"type": "number"},
            "o2_saturation": {"type": "number"},
            "urea": {"type": "number"},
            "crea": {"type": "number"},
            "k": {"type": "number"},
            "gfr": {"type":"number"},
            "sex": {"type": "number"},
            "ethnicity": {"type": "number"},
            "age": {"type": "number"},
            "comorb_score": {"type": "number"},
            "spcfc_comorb": {"type": "number"},
            "had_prev_admin": {"type": "number"},
            "mortality": {"type": "category","options": {"0": "Survival","1": "Death"}}
        }, y_names=["mortality"])

def create_cap_algorithm(model: dict) -> ClassifierAlgorithm:
    """The legacy SVC, with its schema and its package-shipped encoder."""
    return ClassifierAlgorithm(
        title="CAP mortality SVC",
        schema=create_cap_schema(),
        model=model,
        encoder=create_cap_encoder()
    )


def create_curb65_visual() -> Visual:
    """The score visual EASUL's example defines, with a theme that renders."""
    return Visual(title="CURB65 factor", elements=[
        ScoreValue(name="score", title="", round_dp=0),
        FactorBars(name="factors", title="Factors contributing to CURB65",
                   single_block_width=150, height=150),
        FactorTable(name="factor_tab", title="Breakdown and reason for CURB65 scoring"),
    ])

def create_mortality_visual(algorithm, test_dataset) -> MetadataVisual:
    """The mortality model's visual, carrying its explanation and its performance.

    The explainer is supplied rather than fitted here: it is built from a reference
    cohort the package does not distribute (see `scripts/build_explainer.py`). The
    performance measures come from the same kind of cohort (see
    :func:`model_performance`), so they are recorded with the visual rather than
    recomputed on load.
    """

    return MetadataVisual(
        title="Mortality explanation",
        algorithm=algorithm,
        metadata=DatasetMetadata(dataset=test_dataset),
        elements=[
            LimeTablePlot(name="explanation", title="Reasons for the mortality prediction"),
            RocCurve(name="roc", title="ROC curve"),
            HorizContainer(name="hc", title="Metrics", elements=[
                Accuracy(name="accuracy", title="Accuracy", round_dp=1),
                Sensitivity(name="sensitivity", title="Sensitivity", round_dp=1),
                Specificity(name="specificity", title="Specificity", round_dp=1),
                Ppp(name="ppp", title="PPV", round_dp=1),
                Npp(name="npp", title="NPV", round_dp=1),
                Matthews(name="matthews", title="Matthews correlation", round_dp=1),
            ]),
        ]
    )

def create_test_dataset(encoder, schema):
    train_set_norm = pd.read_csv(TEST_DATASET_FILENAME)
    train_set_norm = train_set_norm.dropna()
    train_set_norm = train_set_norm.rename(columns={"Oxygen_Saturation":"o2_saturation", "K":"k", "Comorb_score":"comorb_score","Spcfc_Comorb":"spcfc_comorb", "GFR":"gfr", "age_at_admin":"age", "CREA":"crea","UREA":"urea", "had_Prev_admin":"had_prev_admin", "Mortality":"mortality"})
    return DFDataInput(train_set_norm, schema=schema, encoded_with=encoder, encoder=encoder, convert=False, validate=False)

def build_plan(model) -> Plan:
    """Admission → CURB65 severity → CAP mortality model → outcome.

    With ``explainer``, the mortality step carries a LIME explanation of what the
    model made of the patient; with ``metrics``, it carries the model's performance
    measures (see :func:`model_performance`).
    """
    plan = Plan(title="cap")
    model_algorithm = create_cap_algorithm(model)
    training_dataset = create_test_dataset(encoder=model_algorithm.encoder, schema=model_algorithm.schema)

    plan.add_step("death", EndStep(title="Death predicted"))
    plan.add_step("survival", EndStep(title="Survival predicted"))
    plan.add_step("mortality", AlgorithmStep(
        title="CAP mortality prediction",
        algorithm=model_algorithm,
        source=ConstantSource(title="CAP admission data", data={}),
        visual=create_mortality_visual(model_algorithm, training_dataset),
        decision=BinaryDecision(true_step=plan.get_step("death"),
                                false_step=plan.get_step("survival")),
    ))
    # Every severity band proceeds to the model: CURB65 records severity, the model
    # decides mortality. No clinical policy beyond the legacy plan is invented.
    plan.add_step("curb65", AlgorithmStep(
        title="CURB65 severity",
        algorithm=curb65_score_algorithm(),
        source=ConstantSource(title="CURB65 observations", data={}),
        visual=create_curb65_visual(),
        decision=SelectCaseDecision(cases=[
            DecisionCase(title="CURB65 0-1", true_step=plan.get_step("mortality"),
                         expression=BetweenExpression(input_field="value", from_value=0, to_value=1)),
            DecisionCase(title="CURB65 2", true_step=plan.get_step("mortality"),
                         expression=OperatorExpression(input_field="value", operator=operator.eq, value=2)),
            DecisionCase(title="CURB65 3-5", true_step=plan.get_step("mortality"),
                         expression=BetweenExpression(input_field="value", from_value=3, to_value=5)),
        ]),
    ))
    plan.add_step("admission", StartStep(title="Admission",
                                         next_step=plan.get_step("curb65")))

    return plan


def build_cap_package():
    """The package: encoder, explainer and model performance measures.

    ``metrics`` defaults to the measures recorded from the legacy run
    (:func:`recorded_performance`); pass an empty dict to omit them.
    """
    package = ipso.new(
        "cap",
        description="CURB65 severity and in-hospital mortality prediction for adult CAP patients",
    )

    package.plan = build_plan(load_cap_model())
    package.include(HERE / "tabular_encoder.py", ENCODER_IN_PACKAGE)
    return package


def build_diabetes_package():
    """The diabetes demonstration package, as `examples/diabetes` builds it.

    The model is trained here rather than frozen, so the split is seeded: the
    package's recorded expectation is only meaningful if a rebuild reproduces it.
    """
    import numpy as np

    np.random.seed(DIABETES_SEED)
    dataset = load_diabetes(raw=True, as_classifier=True)
    train, test = dataset.train_test_split(train_size=0.75)

    algorithm = ClassifierAlgorithm(
        title="Diabetes progression",
        model=LogisticRegression(max_iter=5000),
        schema=dataset.schema,
    )
    algorithm.fit(train)

    metrics_visual = MetadataVisual(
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
    explain_visual = MetadataVisual(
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
    plan.add_step("metrics", VisualStep(title="Model metrics", visual=metrics_visual))

    package = ipso.new(
        "diabetes",
        description="Demonstration diabetes progression package",
    )
    package.plan = plan
    return package
