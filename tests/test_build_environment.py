"""Tests for build-environment capture — ipso.environment.

The prototype records versions rather than enforcing an environment: the Python
version and the pinned versions of the package's dependencies, under ``env/``.
"""

import platform
import re
from importlib.metadata import version

from ipso.environment import (PYTHON_VERSION_FILENAME, REQUIREMENTS_FILENAME,
                              build_environment, environment_files,
                              requirements_text, verify_environment)


class TestBuildEnvironment:
    def test_records_the_python_runtime_and_platform(self):
        environment = build_environment()
        assert re.fullmatch(r"\d+\.\d+\.\d+\w*", environment["python"])
        assert environment["implementation"]
        assert environment["platform"]


class TestEnvironmentFiles:
    def test_records_the_python_version(self):
        recorded = environment_files()[f"env/{PYTHON_VERSION_FILENAME}"]
        assert recorded.strip() == platform.python_version()

    def test_pins_the_declared_dependencies(self):
        requirements = environment_files()[f"env/{REQUIREMENTS_FILENAME}"]
        for name in ("attrs", "cloudpickle", "easul", "numpy", "rocrate",
                     "scikit-learn", "skops", "lime"):
            assert f"{name}=={version(name)}" in requirements

    def test_is_versions_only(self):
        requirements = requirements_text()
        assert "--hash" not in requirements
        assert not any(line.startswith("-") for line in requirements.splitlines())
        # Build-only tooling is not part of the recorded runtime.
        assert "pytest" not in requirements

    def test_names_the_build_environment(self):
        assert build_environment()["python"] in requirements_text()


class TestVerifyEnvironment:
    """Loading compares the running environment with the recorded one."""

    def test_no_divergence_for_the_running_environment(self):
        recorded = {
            f"env/{REQUIREMENTS_FILENAME}": f"easul=={version('easul')}\n",
            f"env/{PYTHON_VERSION_FILENAME}": platform.python_version(),
        }
        assert verify_environment(recorded) == []

    def test_reports_a_different_package_version(self):
        recorded = {f"env/{REQUIREMENTS_FILENAME}": "easul==0.0.1\n"}
        divergences = verify_environment(recorded)
        assert any("easul" in text and "0.0.1" in text for text in divergences)

    def test_reports_a_different_python(self):
        recorded = {f"env/{PYTHON_VERSION_FILENAME}": "3.11.1\n"}
        assert any("3.11.1" in text for text in verify_environment(recorded))

    def test_ignores_packages_that_are_not_installed(self):
        recorded = {f"env/{REQUIREMENTS_FILENAME}": "not-a-real-distribution==1.0\n"}
        assert verify_environment(recorded) == []

    def test_nothing_recorded_is_no_divergence(self):
        assert verify_environment({}) == []
