"""Visual metadata carrying a live explainer, round-tripped through a plan.

Uses ipso's own ``Visual`` (metadata as an explicit field, per the legacy
ipso-crate design), so no EASUL ``metadata_filename``/dill path is involved.
The explainer inside the metadata must survive so it can explain new rows.
"""

import numpy as np
import pytest
from easul.algorithm import ClassifierAlgorithm
from easul.plan import Plan
from easul.tests.example import load_diabetes
from easul.visual.element.prediction import LimeTablePlot
from lime.lime_tabular import LimeTabularExplainer
from sklearn.linear_model import LogisticRegression

from ipso.serial import standard_rules
from ipso.serial.blob import opaque_rule
from ipso.serial.easul import easul_rules
from ipso.serial.external import ExternalEntity
from ipso.serial.plan import decode_plan, encode_plan
from ipso.serial.sklearn import sklearn_rules
from ipso.serial.visual import visual_rules
from easul.visual import DatasetMetadata, Metadata, Visual

RULES = (*sklearn_rules(), *easul_rules(), *visual_rules(),
         opaque_rule(LimeTabularExplainer), *standard_rules())


def _build():
    dataset = load_diabetes(raw=True, as_classifier=True)
    train, _ = dataset.train_test_split(train_size=0.75)

    algorithm = ClassifierAlgorithm(
        title="Diabetes progression",
        model=LogisticRegression(max_iter=5000),
        schema=dataset.schema,
    )
    algorithm.fit(train)

    visual = Visual(
        title="Performance",
        algorithm=algorithm,
        metadata=DatasetMetadata(train),
        elements=[LimeTablePlot()],
    )
    plan = Plan(title="diabetes")
    plan.add_algorithm("progression", algorithm)
    plan.add_visual("performance", visual)
    return plan, dataset


@pytest.fixture(scope="module")
def restored():
    plan, dataset = _build()
    structure = encode_plan(plan, RULES)
    return plan, dataset, structure, decode_plan(structure, "diabetes", RULES)


class TestVisualMetadata:
    def test_metadata_is_computed_on_construction(self, restored):
        plan, *_ = restored
        metadata = plan.visuals["performance"].metadata
        assert isinstance(metadata, Metadata)
        assert "lime_explainer" in metadata

    def test_metadata_is_externalised(self, restored):
        _, _, structure, _ = restored
        marker = structure["visuals"]["performance"]["metadata"]
        assert isinstance(marker, ExternalEntity)
        assert marker.path == "visuals/performance.json"

    def test_metadata_restored_with_explainer(self, restored):
        *_, rebuilt = restored
        metadata = rebuilt.visuals["performance"].metadata
        assert isinstance(metadata, Metadata)
        assert isinstance(metadata["lime_explainer"], LimeTabularExplainer)

    def test_restored_explainer_explains_a_new_row_identically(self, restored):
        plan, dataset, _, rebuilt = restored
        predict = lambda x: plan.algorithms["progression"].model.predict_proba(x)
        row = dataset.X[0]
        original = plan.visuals["performance"].metadata["lime_explainer"].explain_instance(
            row, predict, num_features=3, num_samples=300)
        loaded = rebuilt.visuals["performance"].metadata["lime_explainer"].explain_instance(
            row, predict, num_features=3, num_samples=300)
        assert dict(original.local_exp) == dict(loaded.local_exp)
