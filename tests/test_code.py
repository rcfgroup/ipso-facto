"""Tests for importing the code a package carries — ipso.code."""

import sys
import zipfile
from pathlib import Path

import pytest

from ipso.code import make_importable

MODULE = (
    "class Shipped:\n"
    "    def __init__(self, encodings):\n"
    "        self.encodings = encodings\n"
)


@pytest.fixture
def crate(tmp_path):
    source = tmp_path / "shipped_module.py"
    source.write_text(MODULE)
    archive = tmp_path / "crate.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.write(source, arcname="core/encoders/shipped_module.py")
    return archive


def test_a_module_in_a_crate_becomes_importable(crate):
    make_importable(crate)

    import shipped_module

    assert shipped_module.Shipped({"age": 1}).encodings == {"age": 1}


def test_it_reports_what_it_added(crate):
    added = make_importable(crate)

    assert added
    assert all(directory in sys.path for directory in added)


def test_a_crate_without_code_adds_nothing(tmp_path):
    archive = tmp_path / "empty.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("core/plan.json", "{}")

    assert make_importable(archive) == []
