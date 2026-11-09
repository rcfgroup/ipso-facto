"""Tests for running a package in its recorded environment — ipso.runner.

A fresh virtual environment is created from the package's ``env/`` with uv and the
script runs in it, so a package is exercised in the environment it was built in
rather than the one that happens to be running. Installing the recorded
dependencies is exercised by the end-to-end run against a real package; these
tests cover the wiring without a network.
"""

import sys
from pathlib import Path

import pytest

from ipso.runner import run

IPSO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def unpacked(tmp_path):
    """An unpacked package recording the running interpreter, with no dependencies."""
    env_dir = tmp_path / "env"
    env_dir.mkdir()
    (env_dir / "requirements.txt").write_text("# Built with CPython\n")
    (env_dir / "python-version").write_text(
        f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}\n"
    )
    return tmp_path


def test_runs_the_script_inside_a_fresh_environment(unpacked, tmp_path):
    script = tmp_path / "check.py"
    script.write_text(
        "import os, sys\n"
        "assert sys.prefix == os.environ['IPSO_ENVIRONMENT'], sys.prefix\n"
        "assert os.environ['IPSO_PACKAGE']\n"
        # ipso itself is on the path (the recorded requirements pin its deps)
        f"assert os.environ['PYTHONPATH'].split(os.pathsep)[0] == {str(IPSO_ROOT)!r}\n"
    )

    assert run(unpacked, script).returncode == 0


def test_reports_a_failing_script(unpacked, tmp_path):
    script = tmp_path / "fail.py"
    script.write_text("raise SystemExit(3)\n")

    assert run(unpacked, script, check=False).returncode == 3


def test_passes_arguments_to_the_script(unpacked, tmp_path):
    script = tmp_path / "arguments.py"
    script.write_text("import sys\nassert sys.argv[1:] == ['raw', 'out.csv'], sys.argv\n")

    assert run(unpacked, script, args=["raw", "out.csv"]).returncode == 0
