"""Tests for the evidence comparison — scripts/05_compare_evidence.py.

The script is the entry point, so it is exercised as one: over the committed
recordings, which must agree, and over a tampered copy, which must be reported.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

import ipso

SCRIPTS = Path(__file__).parent.parent / "scripts"
SCRIPT = SCRIPTS / "05_compare_evidence.py"
EVIDENCE = SCRIPTS / "evidence"
SYNTHETIC = SCRIPTS / "data" / "synthetic.csv"
PACKAGE = SCRIPTS.parent / "packages" / "cap-0.1.0.zip"


def evidence_for(package, cohort) -> pd.DataFrame:
    """What a package produces for a cohort of patients — as 03 records it."""
    rows = []
    for _, row in cohort.iterrows():
        patient = row.to_dict()
        mortality = package.plan.algorithms["mortality"].single_result(patient)
        rows.append({
            "curb65_result": package.plan.algorithms["curb65"].single_result(patient).value,
            "mort_result": mortality.value,
            "mort_probability": mortality.probabilities[1].probability,
        })
    return pd.DataFrame(rows)

SCRIPT = SCRIPTS / "05_compare_evidence.py"
EVIDENCE = SCRIPTS / "evidence"


@pytest.fixture(scope="module")
def recordings():
    files = sorted(EVIDENCE.glob("evidence_*.csv"))
    if len(files) < 2:
        pytest.skip(f"need package recordings beside {EVIDENCE}; run 00 and 03")
    return files


def run(directory: Path | None = None) -> subprocess.CompletedProcess:
    command = [sys.executable, str(SCRIPT)]
    if directory is not None:
        command.append(str(directory))
    return subprocess.run(command, capture_output=True, text=True)


def test_the_committed_recordings_agree_requires_recordings(recordings):
    result = run()

    assert result.returncode == 0, result.stdout + result.stderr
    assert "ground truth: evidence_raw.csv" in result.stdout
    assert "byte-identical to the ground truth" in result.stdout
    assert "CURB65 scores: identical to the ground truth" in result.stdout
    assert "All recordings agree." in result.stdout


def test_the_committed_explanations_agree_requires_recordings():
    """Byte-identity is not required: LIME's surrogate can differ in the last bits."""
    if len(sorted(EVIDENCE.glob("explanation_*.csv"))) < 2:
        pytest.skip("need explanation recordings beside the evidence")
    result = run()

    assert result.returncode == 0, result.stdout + result.stderr
    assert "ground truth: explanation_raw.csv" in result.stdout
    assert "50 weights" in result.stdout
    section = result.stdout.split("ground truth: explanation_raw.csv")[1]
    recorded = sorted(EVIDENCE.glob("explanation_*.csv"))
    subjects = [path for path in recorded if path.name != "explanation_raw.csv"]
    assert len(subjects) >= 1
    for path in subjects:
        assert f"{path.name}:" in section
    assert "weights agree" in section or "byte-identical" in section
    assert "DIFFERS" not in section


def test_a_changed_explanation_weight_is_reported(tmp_path):
    """A weight the package no longer reproduces, beyond the tolerance, is reported."""
    baseline = pd.read_csv(EVIDENCE / "explanation_raw.csv")
    baseline.to_csv(tmp_path / "explanation_raw.csv", index=False)

    tampered = baseline.copy()
    tampered.loc[0, "weight"] = tampered.loc[0, "weight"] + 0.01
    tampered.to_csv(tmp_path / "explanation_tampered.csv", index=False)

    result = run(tmp_path)

    assert result.returncode == 1
    assert "DIFFERS" in result.stdout
    assert "weight differs by" in result.stdout


def test_a_weight_within_tolerance_is_accepted(tmp_path):
    """Explanation weights are floats from a surrogate fit, not exact outputs."""
    baseline = pd.read_csv(EVIDENCE / "explanation_raw.csv")
    baseline.to_csv(tmp_path / "explanation_raw.csv", index=False)

    drifted = baseline.copy()
    drifted.loc[0, "weight"] = drifted.loc[0, "weight"] + 1e-9
    drifted.to_csv(tmp_path / "explanation_drifted.csv", index=False)

    result = run(tmp_path)

    assert result.returncode == 0
    assert "weights agree" in result.stdout


def test_a_package_that_lost_precision_in_serialisation_is_reported(tmp_path):
    """The failure this comparison exists for: a round trip that changed the model.

    Evidence is generated twice from the CAP package — once as committed, once after
    a serialisation that lost precision — and must be reported as differing.
    """
    cohort = pd.read_csv(SYNTHETIC).head(25).drop(columns=["Unnamed: 0"], errors="ignore")

    faithful = ipso.load(PACKAGE)
    lossy = ipso.load(PACKAGE)
    model = lossy.plan.algorithms["mortality"].model
    model.support_vectors_ = model.support_vectors_.round(2)
    model.dual_coef_ = model.dual_coef_.round(2)

    for name, package in (("evidence_faithful_v3_12_3.csv", faithful),
                          ("evidence_lossy_v3_12_3.csv", lossy)):
        evidence_for(package, cohort).to_csv(tmp_path / name, index=False)

    result = run(tmp_path)

    assert result.returncode == 1
    assert "mort_probability" in result.stdout
    assert "rows differ" in result.stdout


def test_the_committed_measures_agree_requires_recordings():
    """The performance measures are stored in the package; both recordings restore them."""
    if len(sorted(EVIDENCE.glob("measures_*.csv"))) < 2:
        pytest.skip("need measure recordings beside the evidence")
    result = run()

    assert result.returncode == 0, result.stdout + result.stderr
    assert "stored measures: measures_" in result.stdout
    assert "measures_" in result.stdout and "byte-identical" in result.stdout
    assert "All recordings agree." in result.stdout


def test_a_changed_measure_is_reported(tmp_path):
    """A measure the package no longer restores is reported."""
    baseline = pd.DataFrame([{"visual": "mortality", "measure": "accuracy", "value": 0.8}])
    baseline.to_csv(tmp_path / "measures_baseline.csv", index=False)

    tampered = baseline.copy()
    tampered.loc[0, "value"] = 0.9
    tampered.to_csv(tmp_path / "measures_tampered.csv", index=False)

    result = run(tmp_path)

    assert result.returncode == 1
    assert "DIFFERS" in result.stdout
    assert "accuracy" in result.stdout


def test_a_single_recording_is_not_an_error(recordings, tmp_path):
    shutil.copy(recordings[0], tmp_path / recordings[0].name)

    result = run(tmp_path)

    assert result.returncode == 0
    assert "at least two evidence files" in result.stdout
